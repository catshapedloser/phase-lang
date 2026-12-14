use phase_ast::*;
use phase_graph::{GraphIr, NodeKind, ast_to_graph_with_hir, encode_binary};
use phase_hir::{TypeDiag, check_program};
use phase_lexer::{LexError, tokenize};
use phase_parser::{ParseDiag, parse_program};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::autotune::{BackendKind, ScheduleConfig};
use crate::fmt::format_source_preserving_comments;
use crate::sha256_hex;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PatchError {
    #[error("lexer error: {0}")]
    Lex(#[from] LexError),
    #[error("parse error: {0:?}")]
    Parse(Vec<ParseDiag>),
    #[error("HIR check error: {0:?}")]
    Hir(Vec<TypeDiag>),
    #[error("graph encode error: {0}")]
    Graph(String),
    #[error("patch target not found: {0}")]
    TargetNotFound(String),
    #[error("invalid patch operation: {0}")]
    InvalidOp(String),
    #[error("invalid PHPT patch: {0}")]
    InvalidPhpt(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InsertPosition {
    Before,
    After,
    FirstInBlock,
    LastInBlock,
    TopLevel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PatchContractKind {
    Requires,
    Ensures,
}

impl From<PatchContractKind> for ContractKind {
    fn from(k: PatchContractKind) -> Self {
        match k {
            PatchContractKind::Requires => ContractKind::Requires,
            PatchContractKind::Ensures => ContractKind::Ensures,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum PatchOp {
    ReplaceNode {
        target_id: Option<u32>,
        target_fn: Option<String>,
        replacement_src: String,
    },
    InsertNode {
        target_id: Option<u32>,
        target_fn: Option<String>,
        position: InsertPosition,
        node_src: String,
    },
    DeleteNode {
        target_id: Option<u32>,
        target_fn: Option<String>,
    },
    InsertAttr {
        target_id: Option<u32>,
        target_fn: Option<String>,
        attr_src: String,
    },
    SwapSchedule {
        target_id: Option<u32>,
        target_fn: Option<String>,
        attrs: Vec<String>,
    },
    AddContract {
        target_fn: String,
        kind: PatchContractKind,
        expr_src: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchRequest {
    pub module_name: Option<String>,
    pub ops: Vec<PatchOp>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchResult {
    pub formatted_source: String,
    pub graph_ir_sha256: String,
    pub node_count: usize,
    pub edge_count: usize,
    pub patched_fn_names: Vec<String>,
}

pub fn apply_patch(src: &str, req: &PatchRequest) -> Result<PatchResult, PatchError> {
    let tokens = tokenize(0, src)?;
    let mut prog = parse_program(&tokens).map_err(PatchError::Parse)?;
    renumber_preorder(&mut prog);
    let mut next_fresh_id = max_node_id_prog(&mut prog).saturating_add(1);
    let mut patched_fns = Vec::new();

    for op in &req.ops {
        apply_single_op(&mut prog, op, &mut patched_fns, &mut next_fresh_id)?;
    }
    renumber_preorder(&mut prog);

    let formatted_source = format_source_preserving_comments(src, &prog);
    let canon_tokens = tokenize(0, &formatted_source)?;
    let canon_prog = parse_program(&canon_tokens).map_err(PatchError::Parse)?;
    let hir = check_program(&canon_prog).map_err(PatchError::Hir)?;
    let mod_name = req.module_name.as_deref().unwrap_or("main");
    let graph = ast_to_graph_with_hir(&canon_prog, Some(&hir), mod_name);
    let bin = encode_binary(&graph).map_err(|e| PatchError::Graph(e.to_string()))?;
    let graph_ir_sha256 = sha256_hex(&bin);

    Ok(PatchResult {
        formatted_source,
        graph_ir_sha256,
        node_count: graph.nodes.len(),
        edge_count: graph.edges.len(),
        patched_fn_names: patched_fns,
    })
}

fn parse_single_item(src: &str, next_id: &mut u32) -> Result<Item, PatchError> {
    let toks = tokenize(0, src)?;
    let prog = parse_program(&toks).map_err(PatchError::Parse)?;
    if prog.items.len() != 1 {
        return Err(PatchError::InvalidOp(format!(
            "expected single top-level item, got {}",
            prog.items.len()
        )));
    }
    let mut item = prog.items.into_iter().next().unwrap();
    visit_item_nodes_mut(&mut item, &mut |id_opt, span_opt| {
        if let Some(id) = id_opt {
            *id = NodeId(*next_id);
            *next_id = next_id.saturating_add(1);
        }
        if let Some(sp) = span_opt {
            *sp = zero_span();
        }
    });
    Ok(item)
}

fn max_node_id_prog(prog: &mut Program) -> u32 {
    let mut max_id = prog.id.0;
    for it in &mut prog.items {
        visit_item_nodes_mut(it, &mut |id_opt, _| {
            if let Some(id) = id_opt {
                max_id = max_id.max(id.0);
            }
        });
    }
    max_id
}

fn zero_span() -> phase_lexer::Span {
    phase_lexer::Span::new(0, 0, 0, 0, 0)
}

fn visit_attr_nodes_mut(
    a: &mut Attr,
    f: &mut dyn FnMut(Option<&mut NodeId>, Option<&mut phase_lexer::Span>),
) {
    f(Some(&mut a.id), Some(&mut a.span));
    for arg in &mut a.args {
        f(Some(&mut arg.id), Some(&mut arg.span));
        visit_expr_nodes_mut(&mut arg.value, f);
    }
}

fn visit_type_nodes_mut(
    ty: &mut TypeExpr,
    f: &mut dyn FnMut(Option<&mut NodeId>, Option<&mut phase_lexer::Span>),
) {
    f(Some(&mut ty.id), Some(&mut ty.span));
    match &mut ty.base {
        BaseType::Named { path, type_args } => {
            f(None, Some(&mut path.span));
            for t in type_args {
                visit_type_nodes_mut(t, f);
            }
        }
        BaseType::QReg { dim } => visit_const_dim_nodes_mut(dim, f),
        BaseType::Tensor { elem, dims } => {
            visit_type_nodes_mut(elem, f);
            for d in dims {
                visit_expr_nodes_mut(d, f);
            }
        }
        BaseType::Mps { elem, length, chi } => {
            visit_type_nodes_mut(elem, f);
            visit_expr_nodes_mut(length, f);
            visit_expr_nodes_mut(chi, f);
        }
        BaseType::Ref { inner, .. } => match inner.as_mut() {
            RefInner::Slice { elem, len } => {
                visit_type_nodes_mut(elem, f);
                if let Some(l) = len {
                    visit_expr_nodes_mut(l, f);
                }
            }
            RefInner::Type(t) => visit_type_nodes_mut(t, f),
        },
        BaseType::Ptr { inner, .. } => visit_type_nodes_mut(inner, f),
        BaseType::Array { elem, len } => {
            visit_type_nodes_mut(elem, f);
            visit_expr_nodes_mut(len, f);
        }
        BaseType::Tuple(ts) => {
            for t in ts {
                visit_type_nodes_mut(t, f);
            }
        }
        BaseType::Fn { params, ret, .. } => {
            for p in params {
                visit_type_nodes_mut(p, f);
            }
            if let Some(r) = ret {
                visit_type_nodes_mut(r, f);
            }
        }
        BaseType::QBit | BaseType::Unit => {}
    }
}

fn visit_const_dim_nodes_mut(
    dim: &mut ConstDim,
    f: &mut dyn FnMut(Option<&mut NodeId>, Option<&mut phase_lexer::Span>),
) {
    match dim {
        ConstDim::Int { span, .. } | ConstDim::Ident { span, .. } => f(None, Some(span)),
        ConstDim::Expr(e) => visit_expr_nodes_mut(e, f),
    }
}

fn visit_cast_type_nodes_mut(
    ct: &mut CastType,
    f: &mut dyn FnMut(Option<&mut NodeId>, Option<&mut phase_lexer::Span>),
) {
    match ct {
        CastType::Path(p) => f(None, Some(&mut p.span)),
        CastType::Ptr { inner, .. } => visit_cast_type_nodes_mut(inner, f),
        CastType::Paren(t) => visit_type_nodes_mut(t, f),
    }
}

fn visit_pattern_nodes_mut(
    pat: &mut Pattern,
    f: &mut dyn FnMut(Option<&mut NodeId>, Option<&mut phase_lexer::Span>),
) {
    f(Some(&mut pat.id), Some(&mut pat.span));
    match &mut pat.kind {
        PatternKind::Path(p) => f(None, Some(&mut p.span)),
        PatternKind::VariantTuple { path, patterns } => {
            f(None, Some(&mut path.span));
            for p in patterns {
                visit_pattern_nodes_mut(p, f);
            }
        }
        PatternKind::Tuple(patterns) => {
            for p in patterns {
                visit_pattern_nodes_mut(p, f);
            }
        }
        _ => {}
    }
}

fn visit_fn_sig_nodes_mut(
    sig: &mut FnSig,
    f: &mut dyn FnMut(Option<&mut NodeId>, Option<&mut phase_lexer::Span>),
) {
    f(Some(&mut sig.id), Some(&mut sig.span));
    for tp in &mut sig.type_params {
        f(Some(&mut tp.id), Some(&mut tp.span));
    }
    for p in &mut sig.params {
        f(Some(&mut p.id), Some(&mut p.span));
        visit_type_nodes_mut(&mut p.ty, f);
    }
    if let Some(r) = &mut sig.ret_type {
        visit_type_nodes_mut(r, f);
    }
}

fn visit_item_nodes_mut(
    item: &mut Item,
    f: &mut dyn FnMut(Option<&mut NodeId>, Option<&mut phase_lexer::Span>),
) {
    f(Some(&mut item.id), Some(&mut item.span));
    for a in &mut item.attrs {
        visit_attr_nodes_mut(a, f);
    }
    match &mut item.body {
        ItemBody::Mod { .. } => {}
        ItemBody::Use(u) => f(None, Some(&mut u.path.span)),
        ItemBody::Const { ty, value, .. } => {
            visit_type_nodes_mut(ty, f);
            visit_expr_nodes_mut(value, f);
        }
        ItemBody::TypeAlias {
            type_params, ty, ..
        } => {
            for tp in type_params {
                f(Some(&mut tp.id), Some(&mut tp.span));
            }
            visit_type_nodes_mut(ty, f);
        }
        ItemBody::Struct(s) => {
            for tp in &mut s.type_params {
                f(Some(&mut tp.id), Some(&mut tp.span));
            }
            for fld in &mut s.fields {
                f(Some(&mut fld.id), Some(&mut fld.span));
                visit_type_nodes_mut(&mut fld.ty, f);
            }
        }
        ItemBody::SoaTable(s) => {
            for tp in &mut s.type_params {
                f(Some(&mut tp.id), Some(&mut tp.span));
            }
            for fld in &mut s.fields {
                f(Some(&mut fld.id), Some(&mut fld.span));
                visit_type_nodes_mut(&mut fld.ty, f);
            }
        }
        ItemBody::Enum(e) => {
            for tp in &mut e.type_params {
                f(Some(&mut tp.id), Some(&mut tp.span));
            }
            for v in &mut e.variants {
                f(Some(&mut v.id), Some(&mut v.span));
                for p in &mut v.payload {
                    visit_type_nodes_mut(p, f);
                }
            }
        }
        ItemBody::Extern(ext) => {
            for sig in &mut ext.sigs {
                visit_fn_sig_nodes_mut(sig, f);
            }
        }
        ItemBody::Fn(fn_d) => {
            visit_fn_sig_nodes_mut(&mut fn_d.sig, f);
            for c in &mut fn_d.contracts {
                f(Some(&mut c.id), Some(&mut c.span));
                visit_expr_nodes_mut(&mut c.expr, f);
            }
            visit_block_nodes_mut(&mut fn_d.body, f);
        }
        ItemBody::QKernel(q) => {
            f(Some(&mut q.id), Some(&mut q.span));
            for p in &mut q.params {
                f(Some(&mut p.id), Some(&mut p.span));
                visit_type_nodes_mut(&mut p.ty, f);
            }
            if let Some(r) = &mut q.ret_type {
                visit_type_nodes_mut(r, f);
            }
            for c in &mut q.contracts {
                f(Some(&mut c.id), Some(&mut c.span));
                visit_expr_nodes_mut(&mut c.expr, f);
            }
            visit_block_nodes_mut(&mut q.body, f);
        }
    }
}

fn visit_block_nodes_mut(
    blk: &mut Block,
    f: &mut dyn FnMut(Option<&mut NodeId>, Option<&mut phase_lexer::Span>),
) {
    f(Some(&mut blk.id), Some(&mut blk.span));
    for s in &mut blk.stmts {
        visit_stmt_nodes_mut(s, f);
    }
    if let Some(t) = &mut blk.tail {
        visit_tail_nodes_mut(t, f);
    }
}

fn visit_stmt_nodes_mut(
    s: &mut Stmt,
    f: &mut dyn FnMut(Option<&mut NodeId>, Option<&mut phase_lexer::Span>),
) {
    match s {
        Stmt::Tail(t) => visit_tail_nodes_mut(t, f),
        Stmt::ParBlock {
            id,
            span,
            attrs,
            body,
        } => {
            f(Some(id), Some(span));
            for a in attrs {
                visit_attr_nodes_mut(a, f);
            }
            visit_block_nodes_mut(body, f);
        }
        Stmt::ParFor {
            id,
            span,
            attrs,
            var_id,
            var_span,
            iter,
            body,
            ..
        }
        | Stmt::For {
            id,
            span,
            attrs,
            var_id,
            var_span,
            iter,
            body,
            ..
        } => {
            f(Some(id), Some(span));
            for a in attrs {
                visit_attr_nodes_mut(a, f);
            }
            f(Some(var_id), Some(var_span));
            visit_expr_nodes_mut(iter, f);
            visit_block_nodes_mut(body, f);
        }
        Stmt::While {
            id,
            span,
            cond,
            body,
        } => {
            f(Some(id), Some(span));
            visit_expr_nodes_mut(cond, f);
            visit_block_nodes_mut(body, f);
        }
        Stmt::Unsafe { id, span, body } => {
            f(Some(id), Some(span));
            visit_block_nodes_mut(body, f);
        }
    }
}

fn visit_tail_nodes_mut(
    t: &mut TailStmt,
    f: &mut dyn FnMut(Option<&mut NodeId>, Option<&mut phase_lexer::Span>),
) {
    match t {
        TailStmt::Let {
            id,
            span,
            attrs,
            pattern,
            ty,
            init,
            ..
        } => {
            f(Some(id), Some(span));
            for a in attrs {
                visit_attr_nodes_mut(a, f);
            }
            visit_pattern_nodes_mut(pattern, f);
            if let Some(te) = ty {
                visit_type_nodes_mut(te, f);
            }
            visit_expr_nodes_mut(init, f);
        }
        TailStmt::Assign {
            id,
            span,
            lhs,
            rhs,
            ..
        } => {
            f(Some(id), Some(span));
            visit_expr_nodes_mut(lhs, f);
            visit_expr_nodes_mut(rhs, f);
        }
        TailStmt::Return { id, span, value } | TailStmt::Break { id, span, value } => {
            f(Some(id), Some(span));
            if let Some(v) = value {
                visit_expr_nodes_mut(v, f);
            }
        }
        TailStmt::Continue { id, span } => f(Some(id), Some(span)),
        TailStmt::Invariant { id, span, cond } | TailStmt::Assert { id, span, cond } => {
            f(Some(id), Some(span));
            visit_expr_nodes_mut(cond, f);
        }
        TailStmt::Expr(e) => visit_expr_nodes_mut(e, f),
    }
}

fn visit_expr_nodes_mut(
    e: &mut Expr,
    f: &mut dyn FnMut(Option<&mut NodeId>, Option<&mut phase_lexer::Span>),
) {
    f(Some(&mut e.id), Some(&mut e.span));
    match &mut e.kind {
        ExprKind::Path(p) => f(None, Some(&mut p.span)),
        ExprKind::Tuple(es) | ExprKind::Array(es) => {
            for x in es {
                visit_expr_nodes_mut(x, f);
            }
        }
        ExprKind::Block(b) => visit_block_nodes_mut(b, f),
        ExprKind::Region {
            name_span, body, ..
        } => {
            f(None, Some(name_span));
            visit_block_nodes_mut(body, f);
        }
        ExprKind::Alloc { ty, size, .. } => {
            visit_type_nodes_mut(ty, f);
            visit_expr_nodes_mut(size, f);
        }
        ExprKind::QRegNew { dim } => visit_const_dim_nodes_mut(dim, f),
        ExprKind::TensorNew {
            elem_ty,
            dims,
            args,
        } => {
            visit_type_nodes_mut(elem_ty, f);
            for d in dims {
                visit_expr_nodes_mut(d, f);
            }
            for a in args {
                f(Some(&mut a.id), Some(&mut a.span));
                visit_expr_nodes_mut(&mut a.value, f);
            }
        }
        ExprKind::MpsNew {
            elem_ty,
            length,
            chi,
            args,
        } => {
            visit_type_nodes_mut(elem_ty, f);
            visit_expr_nodes_mut(length, f);
            visit_expr_nodes_mut(chi, f);
            for a in args {
                f(Some(&mut a.id), Some(&mut a.span));
                visit_expr_nodes_mut(&mut a.value, f);
            }
        }
        ExprKind::TensorContract { terms, .. } => {
            for t in terms {
                f(Some(&mut t.id), Some(&mut t.span));
            }
        }
        ExprKind::Unary { expr, .. } | ExprKind::FieldAccess { target: expr, .. } => {
            visit_expr_nodes_mut(expr, f);
        }
        ExprKind::Cast { expr, ty } => {
            visit_expr_nodes_mut(expr, f);
            visit_cast_type_nodes_mut(ty, f);
        }
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Range { start: lhs, end: rhs, .. } => {
            visit_expr_nodes_mut(lhs, f);
            visit_expr_nodes_mut(rhs, f);
        }
        ExprKind::Index { target, indices } => {
            visit_expr_nodes_mut(target, f);
            for i in indices {
                visit_expr_nodes_mut(i, f);
            }
        }
        ExprKind::Call { callee, args, .. } => {
            visit_expr_nodes_mut(callee, f);
            for a in args {
                f(Some(&mut a.id), Some(&mut a.span));
                visit_expr_nodes_mut(&mut a.value, f);
            }
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            visit_expr_nodes_mut(cond, f);
            visit_block_nodes_mut(then_block, f);
            let mut next = else_branch.as_mut();
            while let Some(eb) = next {
                match eb {
                    ElseBranch::Block(b) => {
                        visit_block_nodes_mut(b, f);
                        break;
                    }
                    ElseBranch::If(e2) => {
                        if matches!(e2.kind, ExprKind::If { .. }) {
                            f(Some(&mut e2.id), Some(&mut e2.span));
                            if let ExprKind::If {
                                cond,
                                then_block,
                                else_branch,
                            } = &mut e2.kind
                            {
                                visit_expr_nodes_mut(cond, f);
                                visit_block_nodes_mut(then_block, f);
                                next = else_branch.as_mut();
                            } else {
                                unreachable!()
                            }
                        } else {
                            visit_expr_nodes_mut(e2, f);
                            break;
                        }
                    }
                }
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            visit_expr_nodes_mut(scrutinee, f);
            for a in arms {
                f(Some(&mut a.id), Some(&mut a.span));
                visit_pattern_nodes_mut(&mut a.pattern, f);
                visit_expr_nodes_mut(&mut a.body, f);
            }
        }
        ExprKind::ParReduce {
            init,
            var_id,
            var_span,
            iter,
            body,
            ..
        } => {
            visit_expr_nodes_mut(init, f);
            f(Some(var_id), Some(var_span));
            visit_expr_nodes_mut(iter, f);
            visit_block_nodes_mut(body, f);
        }
        ExprKind::Closure { params, body, .. } => {
            for p in params {
                f(Some(&mut p.id), Some(&mut p.span));
            }
            visit_expr_nodes_mut(body, f);
        }
        ExprKind::Literal(_) | ExprKind::Unit => {}
    }
}

fn parse_block_stmts(src: &str, next_id: &mut u32) -> Result<Vec<Stmt>, PatchError> {
    let wrapped = format!("fn __patch_dummy() {{\n{src}\n}}");
    let item = parse_single_item(&wrapped, next_id)?;
    let ItemBody::Fn(f) = item.body else {
        return Err(PatchError::InvalidOp("failed to parse statements".into()));
    };
    let mut out = f.body.stmts;
    if let Some(tail) = f.body.tail {
        out.push(Stmt::Tail(*tail));
    }
    Ok(out)
}

fn parse_single_stmt(src: &str, next_id: &mut u32) -> Result<Stmt, PatchError> {
    let mut stmts = parse_block_stmts(src, next_id)?;
    if stmts.len() != 1 {
        return Err(PatchError::InvalidOp(format!(
            "expected single statement, got {}",
            stmts.len()
        )));
    }
    Ok(stmts.remove(0))
}

fn parse_single_expr(src: &str, next_id: &mut u32) -> Result<Expr, PatchError> {
    let wrapped = format!("fn __patch_dummy() {{\nlet __v = {src}\n}}");
    let item = parse_single_item(&wrapped, next_id)?;
    let ItemBody::Fn(mut f) = item.body else {
        return Err(PatchError::InvalidOp("failed to parse expr".into()));
    };
    if !item.attrs.is_empty()
        || f.sig.name != "__patch_dummy"
        || !f.contracts.is_empty()
        || f.body.tail.is_some()
        || f.body.stmts.len() != 1
    {
        return Err(PatchError::InvalidOp(format!(
            "trailing tokens or statements in expr `{src}`"
        )));
    }
    let stmt = f.body.stmts.remove(0);
    if let Stmt::Tail(TailStmt::Let {
        attrs,
        is_mut: false,
        pattern,
        ty: None,
        init,
        ..
    }) = stmt
    {
        if attrs.is_empty()
            && matches!(&pattern.kind, PatternKind::Path(p) if p.segments == ["__v"])
        {
            return Ok(init);
        }
    }
    Err(PatchError::InvalidOp("expected single expr".into()))
}

fn parse_single_attr(attr_src: &str, next_id: &mut u32) -> Result<Attr, PatchError> {
    let trimmed = attr_src.trim();
    let normalized = if trimmed.starts_with('#') {
        trimmed.to_string()
    } else {
        format!("#{trimmed}")
    };
    let wrapped = format!("{normalized}\nfn __patch_dummy() {{}}");
    let mut item = parse_single_item(&wrapped, next_id)?;
    let valid_fn = matches!(
        &item.body,
        ItemBody::Fn(f)
            if f.sig.name == "__patch_dummy"
                && f.sig.params.is_empty()
                && f.contracts.is_empty()
                && f.body.stmts.is_empty()
                && f.body.tail.is_none()
    );
    if item.attrs.len() != 1 || item.is_pub || !valid_fn {
        return Err(PatchError::InvalidOp(format!(
            "expected 1 attribute from `{attr_src}`"
        )));
    }
    Ok(item.attrs.remove(0))
}

fn parse_contract_clause(
    kind: ContractKind,
    expr_src: &str,
    next_id: &mut u32,
) -> Result<ContractClause, PatchError> {
    let kw = match kind {
        ContractKind::Requires => "requires",
        ContractKind::Ensures => "ensures",
    };
    let wrapped = format!("fn __patch_dummy()\n  {kw} {expr_src}\n{{}}");
    let item = parse_single_item(&wrapped, next_id)?;
    let ItemBody::Fn(mut f) = item.body else {
        return Err(PatchError::InvalidOp("failed to parse contract".into()));
    };
    if !item.attrs.is_empty()
        || f.sig.name != "__patch_dummy"
        || !f.sig.params.is_empty()
        || !f.body.stmts.is_empty()
        || f.body.tail.is_some()
        || f.contracts.len() != 1
    {
        return Err(PatchError::InvalidOp(format!(
            "invalid contract clause `{expr_src}` (expected single `{kw}` predicate)"
        )));
    }
    let clause = f.contracts.remove(0);
    if clause.kind != kind {
        return Err(PatchError::InvalidOp(format!(
            "contract kind mismatch in `{expr_src}`: expected {kw}"
        )));
    }
    Ok(clause)
}

fn parse_single_type_expr(src: &str, next_id: &mut u32) -> Result<TypeExpr, PatchError> {
    let wrapped = format!("type __PatchTy = {src};");
    let item = parse_single_item(&wrapped, next_id)?;
    if let ItemBody::TypeAlias {
        name,
        type_params,
        ty,
    } = item.body
    {
        if item.attrs.is_empty() && name == "__PatchTy" && type_params.is_empty() {
            return Ok(ty);
        }
    }
    Err(PatchError::InvalidOp(format!("expected TypeExpr from `{src}`")))
}

fn parse_single_pattern(src: &str, next_id: &mut u32) -> Result<Pattern, PatchError> {
    let wrapped = format!("fn __patch_dummy() {{ let {src} = 0; }}");
    let item = parse_single_item(&wrapped, next_id)?;
    if let ItemBody::Fn(mut f) = item.body {
        if item.attrs.is_empty()
            && f.sig.name == "__patch_dummy"
            && f.contracts.is_empty()
            && f.body.tail.is_none()
            && f.body.stmts.len() == 1
        {
            if let Stmt::Tail(TailStmt::Let {
                attrs,
                is_mut: false,
                pattern,
                ty: None,
                init,
                ..
            }) = f.body.stmts.remove(0)
            {
                if attrs.is_empty()
                    && matches!(
                        init.kind,
                        ExprKind::Literal(Literal::Int {
                            value: 0,
                            suffix: None,
                            ..
                        })
                    )
                {
                    return Ok(pattern);
                }
            }
        }
    }
    Err(PatchError::InvalidOp(format!("expected Pattern from `{src}`")))
}

fn parse_single_param(src: &str, next_id: &mut u32) -> Result<Param, PatchError> {
    let wrapped = format!("fn __patch_dummy({src}) {{}}");
    let item = parse_single_item(&wrapped, next_id)?;
    if let ItemBody::Fn(mut f) = item.body {
        if item.attrs.is_empty()
            && f.sig.name == "__patch_dummy"
            && f.sig.ret_type.is_none()
            && f.contracts.is_empty()
            && f.body.stmts.is_empty()
            && f.body.tail.is_none()
            && f.sig.params.len() == 1
        {
            return Ok(f.sig.params.remove(0));
        }
    }
    Err(PatchError::InvalidOp(format!("expected Param from `{src}`")))
}

fn parse_single_field(src: &str, next_id: &mut u32) -> Result<FieldDecl, PatchError> {
    let wrapped = format!("struct __PatchStruct {{ {src} }}");
    let item = parse_single_item(&wrapped, next_id)?;
    if let ItemBody::Struct(mut s) = item.body {
        if item.attrs.is_empty() && s.name == "__PatchStruct" && s.fields.len() == 1 {
            return Ok(s.fields.remove(0));
        }
    }
    Err(PatchError::InvalidOp(format!("expected FieldDecl from `{src}`")))
}

fn parse_single_variant(src: &str, next_id: &mut u32) -> Result<VariantDecl, PatchError> {
    let wrapped = format!("enum __PatchEnum {{ {src} }}");
    let item = parse_single_item(&wrapped, next_id)?;
    if let ItemBody::Enum(mut e) = item.body {
        if item.attrs.is_empty() && e.name == "__PatchEnum" && e.variants.len() == 1 {
            return Ok(e.variants.remove(0));
        }
    }
    Err(PatchError::InvalidOp(format!("expected VariantDecl from `{src}`")))
}

fn parse_single_match_arm(src: &str, next_id: &mut u32) -> Result<MatchArm, PatchError> {
    let wrapped = format!("fn __patch_dummy(x: i64) -> i64 {{ match x {{ {src} }} }}");
    let item = parse_single_item(&wrapped, next_id)?;
    if let ItemBody::Fn(f) = item.body {
        if item.attrs.is_empty()
            && f.sig.name == "__patch_dummy"
            && f.contracts.is_empty()
            && f.body.stmts.is_empty()
        {
            if let Some(tail) = f.body.tail {
                if let TailStmt::Expr(e) = *tail {
                    if let ExprKind::Match { mut arms, .. } = e.kind {
                        if arms.len() == 1 {
                            return Ok(arms.remove(0));
                        }
                    }
                }
            }
        }
    }
    Err(PatchError::InvalidOp(format!("expected MatchArm from `{src}`")))
}

fn parse_single_ident(src: &str) -> Result<String, PatchError> {
    let t = src.trim();
    let valid = !t.is_empty()
        && t.chars().enumerate().all(|(i, c)| {
            if i == 0 {
                c.is_ascii_alphabetic() || c == '_'
            } else {
                c.is_ascii_alphanumeric() || c == '_'
            }
        });
    if valid {
        Ok(t.to_string())
    } else {
        Err(PatchError::InvalidOp(format!("expected identifier from `{src}`")))
    }
}

fn item_name(item: &Item) -> Option<&str> {
    match &item.body {
        ItemBody::Mod { name }
        | ItemBody::Const { name, .. }
        | ItemBody::TypeAlias { name, .. } => Some(name.as_str()),
        ItemBody::Struct(s) => Some(s.name.as_str()),
        ItemBody::SoaTable(s) => Some(s.name.as_str()),
        ItemBody::Enum(e) => Some(e.name.as_str()),
        ItemBody::Fn(f) => Some(f.sig.name.as_str()),
        ItemBody::QKernel(q) => Some(q.name.as_str()),
        ItemBody::Use(_) | ItemBody::Extern(_) => None,
    }
}

fn record_fn_name(patched_fns: &mut Vec<String>, name: &str) {
    if !patched_fns.iter().any(|s| s == name) {
        patched_fns.push(name.to_string());
    }
}

fn apply_single_op(
    prog: &mut Program,
    op: &PatchOp,
    patched_fns: &mut Vec<String>,
    next_id: &mut u32,
) -> Result<(), PatchError> {
    match op {
        PatchOp::ReplaceNode {
            target_id,
            target_fn,
            replacement_src,
        } => {
            // Try top-level item replacement by target_fn or target_id
            if let Some(idx) = find_item_idx(prog, *target_id, target_fn.as_deref()) {
                let new_item = parse_single_item(replacement_src, next_id)?;
                if let Some(nm) = item_name(&new_item) {
                    record_fn_name(patched_fns, nm);
                }
                prog.items[idx] = new_item;
                return Ok(());
            }
            let tid = target_id.map(NodeId).ok_or_else(|| {
                PatchError::TargetNotFound(format!(
                    "ReplaceNode target not found (fn={target_fn:?}, id={target_id:?})"
                ))
            })?;
            for item in &mut prog.items {
                let fn_nm = item_name(item).map(ToString::to_string);
                if replace_in_item(item, tid, replacement_src, next_id)? {
                    if let Some(nm) = fn_nm {
                        record_fn_name(patched_fns, &nm);
                    }
                    return Ok(());
                }
            }
            Err(PatchError::TargetNotFound(format!("node {tid:?} not found")))
        }
        PatchOp::InsertNode {
            target_id,
            target_fn,
            position,
            node_src,
        } => {
            if *position == InsertPosition::TopLevel {
                let new_item = parse_single_item(node_src, next_id)?;
                if let Some(nm) = item_name(&new_item) {
                    record_fn_name(patched_fns, nm);
                }
                if let Some(idx) = find_item_idx(prog, *target_id, target_fn.as_deref()) {
                    prog.items.insert(idx, new_item);
                } else {
                    prog.items.push(new_item);
                }
                return Ok(());
            }
            // If targeting a function block via FirstInBlock / LastInBlock
            if matches!(
                position,
                InsertPosition::FirstInBlock | InsertPosition::LastInBlock
            ) {
                if let Some(fn_name) = target_fn.as_deref() {
                    if let Some(idx) = find_item_idx(prog, None, Some(fn_name)) {
                        let new_stmts = parse_block_stmts(node_src, next_id)?;
                        if let Some(blk) = item_body_block_mut(&mut prog.items[idx].body) {
                            insert_into_block(blk, *position, new_stmts);
                            record_fn_name(patched_fns, fn_name);
                            return Ok(());
                        }
                    }
                }
            }
            // Top-level Before/After item
            if matches!(position, InsertPosition::Before | InsertPosition::After) {
                if let Some(idx) = find_item_idx(prog, *target_id, target_fn.as_deref()) {
                    let new_item = parse_single_item(node_src, next_id)?;
                    if let Some(nm) = item_name(&new_item) {
                        record_fn_name(patched_fns, nm);
                    }
                    let insert_idx = if *position == InsertPosition::Before {
                        idx
                    } else {
                        idx + 1
                    };
                    prog.items.insert(insert_idx, new_item);
                    return Ok(());
                }
            }
            let tid = target_id.map(NodeId).ok_or_else(|| {
                PatchError::TargetNotFound(format!(
                    "InsertNode target not found (fn={target_fn:?}, id={target_id:?})"
                ))
            })?;
            let new_stmts = parse_block_stmts(node_src, next_id)?;
            for item in &mut prog.items {
                let fn_nm = item_name(item).map(ToString::to_string);
                if insert_in_item(item, tid, *position, &new_stmts) {
                    if let Some(nm) = fn_nm {
                        record_fn_name(patched_fns, &nm);
                    }
                    return Ok(());
                }
            }
            Err(PatchError::TargetNotFound(format!("node {tid:?} not found")))
        }
        PatchOp::DeleteNode {
            target_id,
            target_fn,
        } => {
            if let Some(idx) = find_item_idx(prog, *target_id, target_fn.as_deref()) {
                if let Some(nm) = item_name(&prog.items[idx]).map(ToString::to_string) {
                    record_fn_name(patched_fns, &nm);
                }
                prog.items.remove(idx);
                return Ok(());
            }
            let tid = target_id.map(NodeId).ok_or_else(|| {
                PatchError::TargetNotFound(format!(
                    "DeleteNode target not found (fn={target_fn:?}, id={target_id:?})"
                ))
            })?;
            for item in &mut prog.items {
                let fn_nm = item_name(item).map(ToString::to_string);
                if delete_in_item(item, tid) {
                    if let Some(nm) = fn_nm {
                        record_fn_name(patched_fns, &nm);
                    }
                    return Ok(());
                }
            }
            Err(PatchError::TargetNotFound(format!("node {tid:?} not found")))
        }
        PatchOp::InsertAttr {
            target_id,
            target_fn,
            attr_src,
        } => {
            let attr = parse_single_attr(attr_src, next_id)?;
            if let Some(idx) = find_item_idx(prog, *target_id, target_fn.as_deref()) {
                if let Some(nm) = item_name(&prog.items[idx]).map(ToString::to_string) {
                    record_fn_name(patched_fns, &nm);
                }
                prog.items[idx].attrs.push(attr);
                return Ok(());
            }
            let tid = target_id.map(NodeId).ok_or_else(|| {
                PatchError::TargetNotFound(format!(
                    "InsertAttr target not found (fn={target_fn:?}, id={target_id:?})"
                ))
            })?;
            for item in &mut prog.items {
                let fn_nm = item_name(item).map(ToString::to_string);
                if insert_attr_in_item(item, tid, &attr) {
                    if let Some(nm) = fn_nm {
                        record_fn_name(patched_fns, &nm);
                    }
                    return Ok(());
                }
            }
            Err(PatchError::TargetNotFound(format!("node {tid:?} not found")))
        }
        PatchOp::SwapSchedule {
            target_id,
            target_fn,
            attrs,
        } => {
            let mut parsed_attrs = Vec::with_capacity(attrs.len());
            for a in attrs {
                parsed_attrs.push(parse_single_attr(a, next_id)?);
            }
            let is_sched_attr = |name: &str| {
                matches!(
                    name,
                    "tile" | "unroll" | "simd" | "gpu" | "fast_math" | "schedule" | "fuse" | "assume_contracts"
                )
            };
            if let Some(idx) = find_item_idx(prog, *target_id, target_fn.as_deref()) {
                if let Some(nm) = item_name(&prog.items[idx]).map(ToString::to_string) {
                    record_fn_name(patched_fns, &nm);
                }
                prog.items[idx].attrs.retain(|a| !is_sched_attr(&a.name));
                prog.items[idx].attrs.extend(parsed_attrs);
                return Ok(());
            }
            let tid = target_id.map(NodeId).ok_or_else(|| {
                PatchError::TargetNotFound(format!(
                    "SwapSchedule target not found (fn={target_fn:?}, id={target_id:?})"
                ))
            })?;
            for item in &mut prog.items {
                let fn_nm = item_name(item).map(ToString::to_string);
                if swap_sched_in_item(item, tid, &parsed_attrs, &is_sched_attr) {
                    if let Some(nm) = fn_nm {
                        record_fn_name(patched_fns, &nm);
                    }
                    return Ok(());
                }
            }
            Err(PatchError::TargetNotFound(format!("node {tid:?} not found")))
        }
        PatchOp::AddContract {
            target_fn,
            kind,
            expr_src,
        } => {
            let clause = parse_contract_clause((*kind).into(), expr_src, next_id)?;
            let idx = find_item_idx(prog, None, Some(target_fn.as_str()))
                .ok_or_else(|| PatchError::TargetNotFound(format!("fn `{target_fn}` not found")))?;
            match &mut prog.items[idx].body {
                ItemBody::Fn(f) => f.contracts.push(clause),
                ItemBody::QKernel(q) => q.contracts.push(clause),
                _ => {
                    return Err(PatchError::InvalidOp(format!(
                        "`{target_fn}` is not a function or qkernel"
                    )));
                }
            }
            record_fn_name(patched_fns, target_fn);
            Ok(())
        }
    }
}

fn find_item_idx(prog: &Program, target_id: Option<u32>, target_fn: Option<&str>) -> Option<usize> {
    if let Some(tid) = target_id {
        if let Some(pos) = prog.items.iter().position(|it| {
            it.id.0 == tid
                || match &it.body {
                    ItemBody::Fn(f) => f.sig.id.0 == tid,
                    ItemBody::QKernel(q) => q.id.0 == tid,
                    _ => false,
                }
        }) {
            return Some(pos);
        }
        // Only fall back to target_fn when target_id was NOT specified (so inner node IDs aren't shadowed!)
        return None;
    }
    if let Some(name) = target_fn {
        return prog.items.iter().position(|it| item_name(it) == Some(name));
    }
    None
}

fn item_body_block_mut(body: &mut ItemBody) -> Option<&mut Block> {
    match body {
        ItemBody::Fn(f) => Some(&mut f.body),
        ItemBody::QKernel(q) => Some(&mut q.body),
        _ => None,
    }
}

fn insert_into_block(blk: &mut Block, position: InsertPosition, stmts: Vec<Stmt>) {
    match position {
        InsertPosition::FirstInBlock => {
            let tail = blk.stmts.split_off(0);
            blk.stmts.extend(stmts);
            blk.stmts.extend(tail);
        }
        InsertPosition::LastInBlock => {
            blk.stmts.extend(stmts);
        }
        _ => {}
    }
}

fn tail_id(t: &TailStmt) -> NodeId {
    match t {
        TailStmt::Let { id, .. }
        | TailStmt::Assign { id, .. }
        | TailStmt::Return { id, .. }
        | TailStmt::Break { id, .. }
        | TailStmt::Continue { id, .. }
        | TailStmt::Invariant { id, .. }
        | TailStmt::Assert { id, .. } => *id,
        TailStmt::Expr(e) => e.id,
    }
}

fn stmt_id(s: &Stmt) -> NodeId {
    match s {
        Stmt::Tail(t) => tail_id(t),
        Stmt::ParBlock { id, .. }
        | Stmt::ParFor { id, .. }
        | Stmt::For { id, .. }
        | Stmt::While { id, .. }
        | Stmt::Unsafe { id, .. } => *id,
    }
}

fn replace_in_attrs(
    attrs: &mut [Attr],
    target: NodeId,
    src: &str,
    next_id: &mut u32,
) -> Result<bool, PatchError> {
    for a in attrs {
        if a.id == target {
            *a = parse_single_attr(src, next_id)?;
            return Ok(true);
        }
        for arg in &mut a.args {
            if arg.id == target {
                arg.value = parse_single_expr(src, next_id)?;
                return Ok(true);
            }
            if replace_in_expr(&mut arg.value, target, src, next_id)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn replace_in_type_expr(
    ty: &mut TypeExpr,
    target: NodeId,
    src: &str,
    next_id: &mut u32,
) -> Result<bool, PatchError> {
    if ty.id == target {
        *ty = parse_single_type_expr(src, next_id)?;
        return Ok(true);
    }
    match &mut ty.base {
        BaseType::Named { type_args, .. } => {
            for ta in type_args {
                if replace_in_type_expr(ta, target, src, next_id)? {
                    return Ok(true);
                }
            }
        }
        BaseType::QReg { dim: ConstDim::Expr(e) } => {
            return replace_in_expr(e, target, src, next_id);
        }
        BaseType::Tensor { elem, dims } => {
            if replace_in_type_expr(elem, target, src, next_id)? {
                return Ok(true);
            }
            for d in dims {
                if replace_in_expr(d, target, src, next_id)? {
                    return Ok(true);
                }
            }
        }
        BaseType::Mps { elem, length, chi } => {
            if replace_in_type_expr(elem, target, src, next_id)?
                || replace_in_expr(length, target, src, next_id)?
                || replace_in_expr(chi, target, src, next_id)?
            {
                return Ok(true);
            }
        }
        BaseType::Ref { inner, .. } => match inner.as_mut() {
            RefInner::Slice { elem, len } => {
                if replace_in_type_expr(elem, target, src, next_id)? {
                    return Ok(true);
                }
                if let Some(l) = len {
                    return replace_in_expr(l, target, src, next_id);
                }
            }
            RefInner::Type(t) => return replace_in_type_expr(t, target, src, next_id),
        },
        BaseType::Ptr { inner, .. } => return replace_in_type_expr(inner, target, src, next_id),
        BaseType::Array { elem, len } => {
            if replace_in_type_expr(elem, target, src, next_id)? {
                return Ok(true);
            }
            return replace_in_expr(len, target, src, next_id);
        }
        BaseType::Tuple(ts) => {
            for t in ts {
                if replace_in_type_expr(t, target, src, next_id)? {
                    return Ok(true);
                }
            }
        }
        BaseType::Fn { params, ret, .. } => {
            for p in params {
                if replace_in_type_expr(p, target, src, next_id)? {
                    return Ok(true);
                }
            }
            if let Some(r) = ret {
                return replace_in_type_expr(r, target, src, next_id);
            }
        }
        BaseType::QBit | BaseType::QReg { .. } | BaseType::Unit => {}
    }
    Ok(false)
}

fn replace_in_pattern(
    pat: &mut Pattern,
    target: NodeId,
    src: &str,
    next_id: &mut u32,
) -> Result<bool, PatchError> {
    if pat.id == target {
        *pat = parse_single_pattern(src, next_id)?;
        return Ok(true);
    }
    match &mut pat.kind {
        PatternKind::VariantTuple { patterns, .. } | PatternKind::Tuple(patterns) => {
            for p in patterns {
                if replace_in_pattern(p, target, src, next_id)? {
                    return Ok(true);
                }
            }
        }
        _ => {}
    }
    Ok(false)
}

fn replace_in_fn_sig(
    sig: &mut FnSig,
    target: NodeId,
    src: &str,
    next_id: &mut u32,
) -> Result<bool, PatchError> {
    for tp in &mut sig.type_params {
        if tp.id == target {
            let (TypeParamKind::Type { name, .. } | TypeParamKind::Region { name }) = &mut tp.kind;
            *name = parse_single_ident(src)?;
            return Ok(true);
        }
    }
    for p in &mut sig.params {
        if p.id == target {
            *p = parse_single_param(src, next_id)?;
            return Ok(true);
        }
        if replace_in_type_expr(&mut p.ty, target, src, next_id)? {
            return Ok(true);
        }
    }
    if let Some(r) = &mut sig.ret_type {
        if replace_in_type_expr(r, target, src, next_id)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn replace_in_item(
    item: &mut Item,
    target: NodeId,
    src: &str,
    next_id: &mut u32,
) -> Result<bool, PatchError> {
    if replace_in_attrs(&mut item.attrs, target, src, next_id)? {
        return Ok(true);
    }
    match &mut item.body {
        ItemBody::Fn(f) => {
            if replace_in_fn_sig(&mut f.sig, target, src, next_id)? {
                return Ok(true);
            }
            for cl in &mut f.contracts {
                if cl.id == target {
                    let parsed = parse_contract_clause(cl.kind, src, next_id)?;
                    *cl = parsed;
                    return Ok(true);
                }
                if replace_in_expr(&mut cl.expr, target, src, next_id)? {
                    return Ok(true);
                }
            }
            replace_in_block(&mut f.body, target, src, next_id)
        }
        ItemBody::QKernel(q) => {
            for p in &mut q.params {
                if p.id == target {
                    *p = parse_single_param(src, next_id)?;
                    return Ok(true);
                }
                if replace_in_type_expr(&mut p.ty, target, src, next_id)? {
                    return Ok(true);
                }
            }
            if let Some(r) = &mut q.ret_type {
                if replace_in_type_expr(r, target, src, next_id)? {
                    return Ok(true);
                }
            }
            for cl in &mut q.contracts {
                if cl.id == target {
                    let parsed = parse_contract_clause(cl.kind, src, next_id)?;
                    *cl = parsed;
                    return Ok(true);
                }
                if replace_in_expr(&mut cl.expr, target, src, next_id)? {
                    return Ok(true);
                }
            }
            replace_in_block(&mut q.body, target, src, next_id)
        }
        ItemBody::Const { ty, value, .. } => {
            if replace_in_type_expr(ty, target, src, next_id)? {
                return Ok(true);
            }
            replace_in_expr(value, target, src, next_id)
        }
        ItemBody::TypeAlias { type_params, ty, .. } => {
            for tp in type_params {
                if tp.id == target {
                    let (TypeParamKind::Type { name, .. } | TypeParamKind::Region { name }) =
                        &mut tp.kind;
                    *name = parse_single_ident(src)?;
                    return Ok(true);
                }
            }
            replace_in_type_expr(ty, target, src, next_id)
        }
        ItemBody::Struct(s) => {
            for tp in &mut s.type_params {
                if tp.id == target {
                    let (TypeParamKind::Type { name, .. } | TypeParamKind::Region { name }) =
                        &mut tp.kind;
                    *name = parse_single_ident(src)?;
                    return Ok(true);
                }
            }
            for f in &mut s.fields {
                if f.id == target {
                    *f = parse_single_field(src, next_id)?;
                    return Ok(true);
                }
                if replace_in_type_expr(&mut f.ty, target, src, next_id)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        ItemBody::SoaTable(s) => {
            for tp in &mut s.type_params {
                if tp.id == target {
                    let (TypeParamKind::Type { name, .. } | TypeParamKind::Region { name }) =
                        &mut tp.kind;
                    *name = parse_single_ident(src)?;
                    return Ok(true);
                }
            }
            for f in &mut s.fields {
                if replace_in_type_expr(&mut f.ty, target, src, next_id)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        ItemBody::Enum(e) => {
            for tp in &mut e.type_params {
                if tp.id == target {
                    let (TypeParamKind::Type { name, .. } | TypeParamKind::Region { name }) =
                        &mut tp.kind;
                    *name = parse_single_ident(src)?;
                    return Ok(true);
                }
            }
            for v in &mut e.variants {
                if v.id == target {
                    *v = parse_single_variant(src, next_id)?;
                    return Ok(true);
                }
                for p in &mut v.payload {
                    if replace_in_type_expr(p, target, src, next_id)? {
                        return Ok(true);
                    }
                }
            }
            Ok(false)
        }
        ItemBody::Extern(ext) => {
            for sig in &mut ext.sigs {
                if sig.id == target {
                    if let ItemBody::Extern(mut new_ext) =
                        parse_single_item(&format!("extern \"{}\" {{ {src} }}", ext.abi), next_id)?
                            .body
                    {
                        if new_ext.sigs.len() == 1 {
                            *sig = new_ext.sigs.remove(0);
                            return Ok(true);
                        }
                    }
                    return Err(PatchError::InvalidOp(format!(
                        "expected extern fn sig from `{src}`"
                    )));
                }
                if replace_in_fn_sig(sig, target, src, next_id)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        ItemBody::Mod { .. } | ItemBody::Use(_) => Ok(false),
    }
}

fn replace_in_block(
    blk: &mut Block,
    target: NodeId,
    src: &str,
    next_id: &mut u32,
) -> Result<bool, PatchError> {
    if blk.id == target {
        let stmts = parse_block_stmts(src, next_id)?;
        blk.stmts = stmts;
        blk.tail = None;
        return Ok(true);
    }
    for s in &mut blk.stmts {
        if stmt_id(s) == target {
            *s = parse_single_stmt(src, next_id)?;
            return Ok(true);
        }
        if replace_in_stmt(s, target, src, next_id)? {
            return Ok(true);
        }
    }
    if let Some(tail) = &mut blk.tail {
        if tail_id(tail) == target {
            let st = parse_single_stmt(src, next_id)?;
            if let Stmt::Tail(new_ts) = st {
                **tail = new_ts;
                return Ok(true);
            } else {
                blk.stmts.push(st);
                blk.tail = None;
                return Ok(true);
            }
        }
        if replace_in_tail(tail, target, src, next_id)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn replace_in_stmt(
    stmt: &mut Stmt,
    target: NodeId,
    src: &str,
    next_id: &mut u32,
) -> Result<bool, PatchError> {
    match stmt {
        Stmt::Tail(t) => replace_in_tail(t, target, src, next_id),
        Stmt::ParBlock { attrs, body, .. } => {
            if replace_in_attrs(attrs, target, src, next_id)? {
                return Ok(true);
            }
            replace_in_block(body, target, src, next_id)
        }
        Stmt::Unsafe { body, .. } => replace_in_block(body, target, src, next_id),
        Stmt::ParFor {
            attrs,
            var_id,
            var,
            iter,
            body,
            ..
        }
        | Stmt::For {
            attrs,
            var_id,
            var,
            iter,
            body,
            ..
        } => {
            if replace_in_attrs(attrs, target, src, next_id)? {
                return Ok(true);
            }
            if *var_id == target {
                *var = parse_single_ident(src)?;
                return Ok(true);
            }
            if replace_in_expr(iter, target, src, next_id)? {
                return Ok(true);
            }
            replace_in_block(body, target, src, next_id)
        }
        Stmt::While { cond, body, .. } => {
            if replace_in_expr(cond, target, src, next_id)? {
                return Ok(true);
            }
            replace_in_block(body, target, src, next_id)
        }
    }
}

fn replace_in_tail(
    t: &mut TailStmt,
    target: NodeId,
    src: &str,
    next_id: &mut u32,
) -> Result<bool, PatchError> {
    match t {
        TailStmt::Let {
            attrs,
            pattern,
            ty,
            init,
            ..
        } => {
            if replace_in_attrs(attrs, target, src, next_id)? {
                return Ok(true);
            }
            if replace_in_pattern(pattern, target, src, next_id)? {
                return Ok(true);
            }
            if let Some(te) = ty {
                if replace_in_type_expr(te, target, src, next_id)? {
                    return Ok(true);
                }
            }
            replace_in_expr(init, target, src, next_id)
        }
        TailStmt::Assign { lhs, rhs, .. } => {
            if replace_in_expr(lhs, target, src, next_id)? {
                return Ok(true);
            }
            replace_in_expr(rhs, target, src, next_id)
        }
        TailStmt::Return { value: Some(v), .. } | TailStmt::Break { value: Some(v), .. } => {
            replace_in_expr(v, target, src, next_id)
        }
        TailStmt::Invariant { cond, .. } | TailStmt::Assert { cond, .. } => {
            replace_in_expr(cond, target, src, next_id)
        }
        TailStmt::Expr(e) => replace_in_expr(e, target, src, next_id),
        _ => Ok(false),
    }
}

fn replace_in_cast_type(
    ct: &mut CastType,
    target: NodeId,
    src: &str,
    next_id: &mut u32,
) -> Result<bool, PatchError> {
    match ct {
        CastType::Paren(t) => replace_in_type_expr(t, target, src, next_id),
        CastType::Ptr { inner, .. } => replace_in_cast_type(inner, target, src, next_id),
        CastType::Path(_) => Ok(false),
    }
}

fn replace_in_expr(
    expr: &mut Expr,
    target: NodeId,
    src: &str,
    next_id: &mut u32,
) -> Result<bool, PatchError> {
    if expr.id == target {
        *expr = parse_single_expr(src, next_id)?;
        return Ok(true);
    }
    match &mut expr.kind {
        ExprKind::Tuple(es) | ExprKind::Array(es) => {
            for e in es {
                if replace_in_expr(e, target, src, next_id)? {
                    return Ok(true);
                }
            }
        }
        ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
            return replace_in_block(b, target, src, next_id);
        }
        ExprKind::Alloc { ty, size, .. } => {
            if replace_in_type_expr(ty, target, src, next_id)? {
                return Ok(true);
            }
            return replace_in_expr(size, target, src, next_id);
        }
        ExprKind::QRegNew {
            dim: ConstDim::Expr(e),
        } => {
            return replace_in_expr(e, target, src, next_id);
        }
        ExprKind::TensorNew {
            elem_ty,
            dims,
            args,
        } => {
            if replace_in_type_expr(elem_ty, target, src, next_id)? {
                return Ok(true);
            }
            for d in dims {
                if replace_in_expr(d, target, src, next_id)? {
                    return Ok(true);
                }
            }
            for a in args {
                if a.id == target {
                    a.value = parse_single_expr(src, next_id)?;
                    return Ok(true);
                }
                if replace_in_expr(&mut a.value, target, src, next_id)? {
                    return Ok(true);
                }
            }
        }
        ExprKind::MpsNew {
            elem_ty,
            length,
            chi,
            args,
        } => {
            if replace_in_type_expr(elem_ty, target, src, next_id)?
                || replace_in_expr(length, target, src, next_id)?
                || replace_in_expr(chi, target, src, next_id)?
            {
                return Ok(true);
            }
            for a in args {
                if a.id == target {
                    a.value = parse_single_expr(src, next_id)?;
                    return Ok(true);
                }
                if replace_in_expr(&mut a.value, target, src, next_id)? {
                    return Ok(true);
                }
            }
        }
        ExprKind::Unary { expr: inner, .. } | ExprKind::FieldAccess { target: inner, .. } => {
            return replace_in_expr(inner, target, src, next_id);
        }
        ExprKind::Cast { expr: inner, ty } => {
            if replace_in_expr(inner, target, src, next_id)? {
                return Ok(true);
            }
            return replace_in_cast_type(ty, target, src, next_id);
        }
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::Range {
            start: lhs,
            end: rhs,
            ..
        } => {
            if replace_in_expr(lhs, target, src, next_id)? {
                return Ok(true);
            }
            return replace_in_expr(rhs, target, src, next_id);
        }
        ExprKind::Index {
            target: tgt,
            indices,
        } => {
            if replace_in_expr(tgt, target, src, next_id)? {
                return Ok(true);
            }
            for idx in indices {
                if replace_in_expr(idx, target, src, next_id)? {
                    return Ok(true);
                }
            }
        }
        ExprKind::Call { callee, args, .. } => {
            if replace_in_expr(callee, target, src, next_id)? {
                return Ok(true);
            }
            for a in args {
                if a.id == target {
                    a.value = parse_single_expr(src, next_id)?;
                    return Ok(true);
                }
                if replace_in_expr(&mut a.value, target, src, next_id)? {
                    return Ok(true);
                }
            }
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            if replace_in_expr(cond, target, src, next_id)?
                || replace_in_block(then_block, target, src, next_id)?
            {
                return Ok(true);
            }
            let mut next = else_branch.as_mut();
            while let Some(eb) = next {
                match eb {
                    ElseBranch::Block(b) => return replace_in_block(b, target, src, next_id),
                    ElseBranch::If(e) => {
                        if e.id == target || !matches!(e.kind, ExprKind::If { .. }) {
                            return replace_in_expr(e, target, src, next_id);
                        }
                        if let ExprKind::If {
                            cond,
                            then_block,
                            else_branch,
                        } = &mut e.kind
                        {
                            if replace_in_expr(cond, target, src, next_id)?
                                || replace_in_block(then_block, target, src, next_id)?
                            {
                                return Ok(true);
                            }
                            next = else_branch.as_mut();
                        } else {
                            unreachable!()
                        }
                    }
                }
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            if replace_in_expr(scrutinee, target, src, next_id)? {
                return Ok(true);
            }
            for arm in arms {
                if arm.id == target {
                    *arm = parse_single_match_arm(src, next_id)?;
                    return Ok(true);
                }
                if replace_in_pattern(&mut arm.pattern, target, src, next_id)? {
                    return Ok(true);
                }
                if replace_in_expr(&mut arm.body, target, src, next_id)? {
                    return Ok(true);
                }
            }
        }
        ExprKind::ParReduce {
            init,
            var_id,
            var,
            iter,
            body,
            ..
        } => {
            if *var_id == target {
                *var = parse_single_ident(src)?;
                return Ok(true);
            }
            if replace_in_expr(init, target, src, next_id)?
                || replace_in_expr(iter, target, src, next_id)?
                || replace_in_block(body, target, src, next_id)?
            {
                return Ok(true);
            }
        }
        ExprKind::Closure { params, body, .. } => {
            for p in params {
                if p.id == target {
                    p.name = parse_single_ident(src)?;
                    return Ok(true);
                }
            }
            return replace_in_expr(body, target, src, next_id);
        }
        ExprKind::Literal(_)
        | ExprKind::Path(_)
        | ExprKind::Unit
        | ExprKind::QRegNew { .. }
        | ExprKind::TensorContract { .. } => {}
    }
    Ok(false)
}

fn insert_in_item(
    item: &mut Item,
    target: NodeId,
    pos: InsertPosition,
    new_stmts: &[Stmt],
) -> bool {
    if let Some(blk) = item_body_block_mut(&mut item.body) {
        return insert_in_block(blk, target, pos, new_stmts);
    }
    false
}

fn insert_in_block(
    blk: &mut Block,
    target: NodeId,
    pos: InsertPosition,
    new_stmts: &[Stmt],
) -> bool {
    if blk.id == target {
        insert_into_block(blk, pos, new_stmts.to_vec());
        return true;
    }
    for i in 0..blk.stmts.len() {
        if stmt_id(&blk.stmts[i]) == target {
            let idx = if pos == InsertPosition::Before { i } else { i + 1 };
            let tail = blk.stmts.split_off(idx);
            blk.stmts.extend(new_stmts.iter().cloned());
            blk.stmts.extend(tail);
            return true;
        }
        if insert_in_stmt(&mut blk.stmts[i], target, pos, new_stmts) {
            return true;
        }
    }
    if let Some(tail) = &mut blk.tail {
        if tail_id(tail) == target {
            if pos == InsertPosition::Before {
                blk.stmts.extend(new_stmts.iter().cloned());
            } else {
                let prev_tail = blk.tail.take().unwrap();
                blk.stmts.push(Stmt::Tail(*prev_tail));
                blk.stmts.extend(new_stmts.iter().cloned());
            }
            return true;
        }
        return insert_in_tail(tail, target, pos, new_stmts);
    }
    false
}

fn insert_in_stmt(stmt: &mut Stmt, target: NodeId, pos: InsertPosition, new_stmts: &[Stmt]) -> bool {
    match stmt {
        Stmt::Tail(t) => insert_in_tail(t, target, pos, new_stmts),
        Stmt::ParBlock { body, .. } | Stmt::Unsafe { body, .. } => {
            insert_in_block(body, target, pos, new_stmts)
        }
        Stmt::ParFor { iter, body, .. } | Stmt::For { iter, body, .. } => {
            insert_in_expr(iter, target, pos, new_stmts)
                || insert_in_block(body, target, pos, new_stmts)
        }
        Stmt::While { cond, body, .. } => {
            insert_in_expr(cond, target, pos, new_stmts)
                || insert_in_block(body, target, pos, new_stmts)
        }
    }
}

fn insert_in_tail(t: &mut TailStmt, target: NodeId, pos: InsertPosition, new_stmts: &[Stmt]) -> bool {
    match t {
        TailStmt::Let { init, .. } => insert_in_expr(init, target, pos, new_stmts),
        TailStmt::Assign { lhs, rhs, .. } => {
            insert_in_expr(lhs, target, pos, new_stmts)
                || insert_in_expr(rhs, target, pos, new_stmts)
        }
        TailStmt::Return { value: Some(v), .. } | TailStmt::Break { value: Some(v), .. } => {
            insert_in_expr(v, target, pos, new_stmts)
        }
        TailStmt::Invariant { cond, .. } | TailStmt::Assert { cond, .. } => {
            insert_in_expr(cond, target, pos, new_stmts)
        }
        TailStmt::Expr(e) => insert_in_expr(e, target, pos, new_stmts),
        _ => false,
    }
}

fn insert_in_expr(expr: &mut Expr, target: NodeId, pos: InsertPosition, new_stmts: &[Stmt]) -> bool {
    match &mut expr.kind {
        ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
            insert_in_block(b, target, pos, new_stmts)
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            if insert_in_expr(cond, target, pos, new_stmts)
                || insert_in_block(then_block, target, pos, new_stmts)
            {
                return true;
            }
            let mut next = else_branch.as_mut();
            while let Some(eb) = next {
                match eb {
                    ElseBranch::Block(b) => return insert_in_block(b, target, pos, new_stmts),
                    ElseBranch::If(e) => {
                        if matches!(e.kind, ExprKind::If { .. }) {
                            if let ExprKind::If {
                                cond,
                                then_block,
                                else_branch,
                            } = &mut e.kind
                            {
                                if insert_in_expr(cond, target, pos, new_stmts)
                                    || insert_in_block(then_block, target, pos, new_stmts)
                                {
                                    return true;
                                }
                                next = else_branch.as_mut();
                            } else {
                                unreachable!()
                            }
                        } else {
                            return insert_in_expr(e, target, pos, new_stmts);
                        }
                    }
                }
            }
            false
        }
        ExprKind::Match { scrutinee, arms } => {
            if insert_in_expr(scrutinee, target, pos, new_stmts) {
                return true;
            }
            for arm in arms {
                if insert_in_expr(&mut arm.body, target, pos, new_stmts) {
                    return true;
                }
            }
            false
        }
        ExprKind::ParReduce { init, iter, body, .. } => {
            insert_in_expr(init, target, pos, new_stmts)
                || insert_in_expr(iter, target, pos, new_stmts)
                || insert_in_block(body, target, pos, new_stmts)
        }
        ExprKind::Closure { body, .. } => insert_in_expr(body, target, pos, new_stmts),
        ExprKind::Tuple(es) | ExprKind::Array(es) => {
            es.iter_mut().any(|e| insert_in_expr(e, target, pos, new_stmts))
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::FieldAccess { target: inner, .. } => {
            insert_in_expr(inner, target, pos, new_stmts)
        }
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::Range {
            start: lhs,
            end: rhs,
            ..
        } => {
            insert_in_expr(lhs, target, pos, new_stmts)
                || insert_in_expr(rhs, target, pos, new_stmts)
        }
        ExprKind::Index {
            target: tgt,
            indices,
        } => {
            insert_in_expr(tgt, target, pos, new_stmts)
                || indices
                    .iter_mut()
                    .any(|idx| insert_in_expr(idx, target, pos, new_stmts))
        }
        ExprKind::Call { callee, args, .. } => {
            insert_in_expr(callee, target, pos, new_stmts)
                || args
                    .iter_mut()
                    .any(|a| insert_in_expr(&mut a.value, target, pos, new_stmts))
        }
        _ => false,
    }
}

fn delete_in_item(item: &mut Item, target: NodeId) -> bool {
    let orig_len = item.attrs.len();
    item.attrs.retain(|a| a.id != target);
    if item.attrs.len() != orig_len {
        return true;
    }
    match &mut item.body {
        ItemBody::Fn(f) => {
            let p_len = f.sig.params.len();
            f.sig.params.retain(|p| p.id != target);
            if f.sig.params.len() != p_len {
                return true;
            }
            let tp_len = f.sig.type_params.len();
            f.sig.type_params.retain(|tp| tp.id != target);
            if f.sig.type_params.len() != tp_len {
                return true;
            }
            let cl_len = f.contracts.len();
            f.contracts.retain(|c| c.id != target);
            if f.contracts.len() != cl_len {
                return true;
            }
            delete_in_block(&mut f.body, target)
        }
        ItemBody::QKernel(q) => {
            let p_len = q.params.len();
            q.params.retain(|p| p.id != target);
            if q.params.len() != p_len {
                return true;
            }
            let cl_len = q.contracts.len();
            q.contracts.retain(|c| c.id != target);
            if q.contracts.len() != cl_len {
                return true;
            }
            delete_in_block(&mut q.body, target)
        }
        ItemBody::Struct(s) => {
            let flen = s.fields.len();
            s.fields.retain(|f| f.id != target);
            s.fields.len() != flen
        }
        ItemBody::SoaTable(s) => {
            let flen = s.fields.len();
            s.fields.retain(|f| f.id != target);
            s.fields.len() != flen
        }
        ItemBody::Enum(e) => {
            let vlen = e.variants.len();
            e.variants.retain(|v| v.id != target);
            e.variants.len() != vlen
        }
        ItemBody::Extern(ext) => {
            let slen = ext.sigs.len();
            ext.sigs.retain(|s| s.id != target);
            ext.sigs.len() != slen
        }
        ItemBody::Const { value, .. } => delete_in_expr(value, target),
        _ => false,
    }
}

fn delete_in_block(blk: &mut Block, target: NodeId) -> bool {
    if let Some(pos) = blk.stmts.iter().position(|s| stmt_id(s) == target) {
        blk.stmts.remove(pos);
        return true;
    }
    for s in &mut blk.stmts {
        if delete_in_stmt(s, target) {
            return true;
        }
    }
    if let Some(tail) = &mut blk.tail {
        if tail_id(tail) == target {
            blk.tail = None;
            return true;
        }
        return delete_in_tail(tail, target);
    }
    false
}

fn delete_in_stmt(stmt: &mut Stmt, target: NodeId) -> bool {
    match stmt {
        Stmt::Tail(t) => delete_in_tail(t, target),
        Stmt::ParBlock { attrs, body, .. } => {
            let len = attrs.len();
            attrs.retain(|a| a.id != target);
            if attrs.len() != len {
                return true;
            }
            delete_in_block(body, target)
        }
        Stmt::ParFor {
            attrs, iter, body, ..
        }
        | Stmt::For {
            attrs, iter, body, ..
        } => {
            let len = attrs.len();
            attrs.retain(|a| a.id != target);
            if attrs.len() != len {
                return true;
            }
            delete_in_expr(iter, target) || delete_in_block(body, target)
        }
        Stmt::While { cond, body, .. } => {
            delete_in_expr(cond, target) || delete_in_block(body, target)
        }
        Stmt::Unsafe { body, .. } => delete_in_block(body, target),
    }
}

fn delete_in_tail(t: &mut TailStmt, target: NodeId) -> bool {
    match t {
        TailStmt::Let { attrs, init, .. } => {
            let len = attrs.len();
            attrs.retain(|a| a.id != target);
            if attrs.len() != len {
                return true;
            }
            delete_in_expr(init, target)
        }
        TailStmt::Assign { lhs, rhs, .. } => {
            delete_in_expr(lhs, target) || delete_in_expr(rhs, target)
        }
        TailStmt::Return { value: Some(v), .. } | TailStmt::Break { value: Some(v), .. } => {
            delete_in_expr(v, target)
        }
        TailStmt::Invariant { cond, .. } | TailStmt::Assert { cond, .. } => {
            delete_in_expr(cond, target)
        }
        TailStmt::Expr(e) => delete_in_expr(e, target),
        _ => false,
    }
}

fn delete_in_expr(expr: &mut Expr, target: NodeId) -> bool {
    match &mut expr.kind {
        ExprKind::Block(b) | ExprKind::Region { body: b, .. } => delete_in_block(b, target),
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            if delete_in_expr(cond, target) || delete_in_block(then_block, target) {
                return true;
            }
            let mut next = else_branch.as_mut();
            while let Some(eb) = next {
                match eb {
                    ElseBranch::Block(b) => return delete_in_block(b, target),
                    ElseBranch::If(e) => {
                        if matches!(e.kind, ExprKind::If { .. }) {
                            if let ExprKind::If {
                                cond,
                                then_block,
                                else_branch,
                            } = &mut e.kind
                            {
                                if delete_in_expr(cond, target) || delete_in_block(then_block, target) {
                                    return true;
                                }
                                next = else_branch.as_mut();
                            } else {
                                unreachable!()
                            }
                        } else {
                            return delete_in_expr(e, target);
                        }
                    }
                }
            }
            false
        }
        ExprKind::Match { scrutinee, arms } => {
            if delete_in_expr(scrutinee, target) {
                return true;
            }
            let alen = arms.len();
            arms.retain(|a| a.id != target);
            if arms.len() != alen {
                return true;
            }
            arms.iter_mut().any(|a| delete_in_expr(&mut a.body, target))
        }
        ExprKind::ParReduce { init, iter, body, .. } => {
            delete_in_expr(init, target)
                || delete_in_expr(iter, target)
                || delete_in_block(body, target)
        }
        ExprKind::Closure { body, .. } => delete_in_expr(body, target),
        ExprKind::Tuple(es) | ExprKind::Array(es) => es.iter_mut().any(|e| delete_in_expr(e, target)),
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::FieldAccess { target: inner, .. } => delete_in_expr(inner, target),
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::Range {
            start: lhs,
            end: rhs,
            ..
        } => delete_in_expr(lhs, target) || delete_in_expr(rhs, target),
        ExprKind::Index {
            target: tgt,
            indices,
        } => delete_in_expr(tgt, target) || indices.iter_mut().any(|idx| delete_in_expr(idx, target)),
        ExprKind::Call { callee, args, .. } => {
            delete_in_expr(callee, target)
                || args.iter_mut().any(|a| delete_in_expr(&mut a.value, target))
        }
        _ => false,
    }
}

fn insert_attr_in_item(item: &mut Item, target: NodeId, attr: &Attr) -> bool {
    if let Some(blk) = item_body_block_mut(&mut item.body) {
        return insert_attr_in_block(blk, target, attr);
    }
    false
}

fn insert_attr_in_block(blk: &mut Block, target: NodeId, attr: &Attr) -> bool {
    for s in &mut blk.stmts {
        if stmt_id(s) == target {
            match s {
                Stmt::ParBlock { attrs, .. }
                | Stmt::ParFor { attrs, .. }
                | Stmt::For { attrs, .. } => {
                    attrs.push(attr.clone());
                    return true;
                }
                Stmt::Tail(TailStmt::Let { attrs, .. }) => {
                    attrs.push(attr.clone());
                    return true;
                }
                _ => {}
            }
        }
        match s {
            Stmt::ParBlock { body, .. }
            | Stmt::Unsafe { body, .. } => {
                if insert_attr_in_block(body, target, attr) {
                    return true;
                }
            }
            Stmt::ParFor { iter, body, .. } | Stmt::For { iter, body, .. } => {
                if insert_attr_in_expr(iter, target, attr)
                    || insert_attr_in_block(body, target, attr)
                {
                    return true;
                }
            }
            Stmt::While { cond, body, .. } => {
                if insert_attr_in_expr(cond, target, attr)
                    || insert_attr_in_block(body, target, attr)
                {
                    return true;
                }
            }
            Stmt::Tail(t) => {
                if insert_attr_in_tail(t, target, attr) {
                    return true;
                }
            }
        }
    }
    if let Some(tail) = &mut blk.tail {
        if let TailStmt::Let { id, attrs, .. } = tail.as_mut() {
            if *id == target {
                attrs.push(attr.clone());
                return true;
            }
        }
        return insert_attr_in_tail(tail.as_mut(), target, attr);
    }
    false
}

fn insert_attr_in_tail(t: &mut TailStmt, target: NodeId, attr: &Attr) -> bool {
    match t {
        TailStmt::Let { init, .. } => insert_attr_in_expr(init, target, attr),
        TailStmt::Assign { lhs, rhs, .. } => {
            insert_attr_in_expr(lhs, target, attr) || insert_attr_in_expr(rhs, target, attr)
        }
        TailStmt::Return { value: Some(v), .. } | TailStmt::Break { value: Some(v), .. } => {
            insert_attr_in_expr(v, target, attr)
        }
        TailStmt::Invariant { cond, .. } | TailStmt::Assert { cond, .. } => {
            insert_attr_in_expr(cond, target, attr)
        }
        TailStmt::Expr(e) => insert_attr_in_expr(e, target, attr),
        _ => false,
    }
}

fn insert_attr_in_expr(expr: &mut Expr, target: NodeId, attr: &Attr) -> bool {
    match &mut expr.kind {
        ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
            insert_attr_in_block(b, target, attr)
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            if insert_attr_in_expr(cond, target, attr)
                || insert_attr_in_block(then_block, target, attr)
            {
                return true;
            }
            let mut next = else_branch.as_mut();
            while let Some(eb) = next {
                match eb {
                    ElseBranch::Block(b) => return insert_attr_in_block(b, target, attr),
                    ElseBranch::If(e) => {
                        if matches!(e.kind, ExprKind::If { .. }) {
                            if let ExprKind::If {
                                cond,
                                then_block,
                                else_branch,
                            } = &mut e.kind
                            {
                                if insert_attr_in_expr(cond, target, attr)
                                    || insert_attr_in_block(then_block, target, attr)
                                {
                                    return true;
                                }
                                next = else_branch.as_mut();
                            } else {
                                unreachable!()
                            }
                        } else {
                            return insert_attr_in_expr(e, target, attr);
                        }
                    }
                }
            }
            false
        }
        ExprKind::Match { scrutinee, arms } => {
            if insert_attr_in_expr(scrutinee, target, attr) {
                return true;
            }
            arms.iter_mut()
                .any(|arm| insert_attr_in_expr(&mut arm.body, target, attr))
        }
        ExprKind::ParReduce { init, iter, body, .. } => {
            insert_attr_in_expr(init, target, attr)
                || insert_attr_in_expr(iter, target, attr)
                || insert_attr_in_block(body, target, attr)
        }
        ExprKind::Closure { body, .. } => insert_attr_in_expr(body, target, attr),
        ExprKind::Tuple(es) | ExprKind::Array(es) => {
            es.iter_mut().any(|e| insert_attr_in_expr(e, target, attr))
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::FieldAccess { target: inner, .. } => {
            insert_attr_in_expr(inner, target, attr)
        }
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::Range {
            start: lhs,
            end: rhs,
            ..
        } => insert_attr_in_expr(lhs, target, attr) || insert_attr_in_expr(rhs, target, attr),
        ExprKind::Index { target: tgt, indices } => {
            insert_attr_in_expr(tgt, target, attr)
                || indices
                    .iter_mut()
                    .any(|idx| insert_attr_in_expr(idx, target, attr))
        }
        ExprKind::Call { callee, args, .. } => {
            insert_attr_in_expr(callee, target, attr)
                || args
                    .iter_mut()
                    .any(|a| insert_attr_in_expr(&mut a.value, target, attr))
        }
        ExprKind::Alloc { size, .. } => insert_attr_in_expr(size, target, attr),
        ExprKind::QRegNew {
            dim: ConstDim::Expr(e),
        } => insert_attr_in_expr(e, target, attr),
        ExprKind::TensorNew { dims, args, .. } => {
            dims.iter_mut()
                .any(|d| insert_attr_in_expr(d, target, attr))
                || args
                    .iter_mut()
                    .any(|a| insert_attr_in_expr(&mut a.value, target, attr))
        }
        ExprKind::MpsNew {
            length, chi, args, ..
        } => {
            insert_attr_in_expr(length, target, attr)
                || insert_attr_in_expr(chi, target, attr)
                || args
                    .iter_mut()
                    .any(|a| insert_attr_in_expr(&mut a.value, target, attr))
        }
        _ => false,
    }
}

fn swap_sched_in_item(
    item: &mut Item,
    target: NodeId,
    new_attrs: &[Attr],
    is_sched_attr: &dyn Fn(&str) -> bool,
) -> bool {
    if let Some(blk) = item_body_block_mut(&mut item.body) {
        return swap_sched_in_block(blk, target, new_attrs, is_sched_attr);
    }
    false
}

fn swap_sched_in_block(
    blk: &mut Block,
    target: NodeId,
    new_attrs: &[Attr],
    is_sched_attr: &dyn Fn(&str) -> bool,
) -> bool {
    for s in &mut blk.stmts {
        if stmt_id(s) == target {
            if let Stmt::ParBlock { attrs, .. }
            | Stmt::ParFor { attrs, .. }
            | Stmt::For { attrs, .. } = s
            {
                attrs.retain(|a| !is_sched_attr(&a.name));
                attrs.extend(new_attrs.iter().cloned());
                return true;
            }
        }
        match s {
            Stmt::ParBlock { body, .. }
            | Stmt::Unsafe { body, .. } => {
                if swap_sched_in_block(body, target, new_attrs, is_sched_attr) {
                    return true;
                }
            }
            Stmt::ParFor { iter, body, .. } | Stmt::For { iter, body, .. } => {
                if swap_sched_in_expr(iter, target, new_attrs, is_sched_attr)
                    || swap_sched_in_block(body, target, new_attrs, is_sched_attr)
                {
                    return true;
                }
            }
            Stmt::While { cond, body, .. } => {
                if swap_sched_in_expr(cond, target, new_attrs, is_sched_attr)
                    || swap_sched_in_block(body, target, new_attrs, is_sched_attr)
                {
                    return true;
                }
            }
            Stmt::Tail(t) => {
                if swap_sched_in_tail(t, target, new_attrs, is_sched_attr) {
                    return true;
                }
            }
        }
    }
    if let Some(tail) = &mut blk.tail {
        return swap_sched_in_tail(tail.as_mut(), target, new_attrs, is_sched_attr);
    }
    false
}

fn swap_sched_in_tail(
    t: &mut TailStmt,
    target: NodeId,
    new_attrs: &[Attr],
    is_sched_attr: &dyn Fn(&str) -> bool,
) -> bool {
    match t {
        TailStmt::Let { init, .. } => swap_sched_in_expr(init, target, new_attrs, is_sched_attr),
        TailStmt::Assign { lhs, rhs, .. } => {
            swap_sched_in_expr(lhs, target, new_attrs, is_sched_attr)
                || swap_sched_in_expr(rhs, target, new_attrs, is_sched_attr)
        }
        TailStmt::Return { value: Some(v), .. } | TailStmt::Break { value: Some(v), .. } => {
            swap_sched_in_expr(v, target, new_attrs, is_sched_attr)
        }
        TailStmt::Invariant { cond, .. } | TailStmt::Assert { cond, .. } => {
            swap_sched_in_expr(cond, target, new_attrs, is_sched_attr)
        }
        TailStmt::Expr(e) => swap_sched_in_expr(e, target, new_attrs, is_sched_attr),
        _ => false,
    }
}

fn swap_sched_in_expr(
    expr: &mut Expr,
    target: NodeId,
    new_attrs: &[Attr],
    is_sched_attr: &dyn Fn(&str) -> bool,
) -> bool {
    match &mut expr.kind {
        ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
            swap_sched_in_block(b, target, new_attrs, is_sched_attr)
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            if swap_sched_in_expr(cond, target, new_attrs, is_sched_attr)
                || swap_sched_in_block(then_block, target, new_attrs, is_sched_attr)
            {
                return true;
            }
            let mut next = else_branch.as_mut();
            while let Some(eb) = next {
                match eb {
                    ElseBranch::Block(b) => {
                        return swap_sched_in_block(b, target, new_attrs, is_sched_attr);
                    }
                    ElseBranch::If(e) => {
                        if matches!(e.kind, ExprKind::If { .. }) {
                            if let ExprKind::If {
                                cond,
                                then_block,
                                else_branch,
                            } = &mut e.kind
                            {
                                if swap_sched_in_expr(cond, target, new_attrs, is_sched_attr)
                                    || swap_sched_in_block(
                                        then_block,
                                        target,
                                        new_attrs,
                                        is_sched_attr,
                                    )
                                {
                                    return true;
                                }
                                next = else_branch.as_mut();
                            } else {
                                unreachable!()
                            }
                        } else {
                            return swap_sched_in_expr(e, target, new_attrs, is_sched_attr);
                        }
                    }
                }
            }
            false
        }
        ExprKind::Match { scrutinee, arms } => {
            if swap_sched_in_expr(scrutinee, target, new_attrs, is_sched_attr) {
                return true;
            }
            arms.iter_mut()
                .any(|arm| swap_sched_in_expr(&mut arm.body, target, new_attrs, is_sched_attr))
        }
        ExprKind::ParReduce { init, iter, body, .. } => {
            swap_sched_in_expr(init, target, new_attrs, is_sched_attr)
                || swap_sched_in_expr(iter, target, new_attrs, is_sched_attr)
                || swap_sched_in_block(body, target, new_attrs, is_sched_attr)
        }
        ExprKind::Closure { body, .. } => {
            swap_sched_in_expr(body, target, new_attrs, is_sched_attr)
        }
        ExprKind::Tuple(es) | ExprKind::Array(es) => es
            .iter_mut()
            .any(|e| swap_sched_in_expr(e, target, new_attrs, is_sched_attr)),
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::FieldAccess { target: inner, .. } => {
            swap_sched_in_expr(inner, target, new_attrs, is_sched_attr)
        }
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::Range {
            start: lhs,
            end: rhs,
            ..
        } => {
            swap_sched_in_expr(lhs, target, new_attrs, is_sched_attr)
                || swap_sched_in_expr(rhs, target, new_attrs, is_sched_attr)
        }
        ExprKind::Index { target: tgt, indices } => {
            swap_sched_in_expr(tgt, target, new_attrs, is_sched_attr)
                || indices
                    .iter_mut()
                    .any(|idx| swap_sched_in_expr(idx, target, new_attrs, is_sched_attr))
        }
        ExprKind::Call { callee, args, .. } => {
            swap_sched_in_expr(callee, target, new_attrs, is_sched_attr)
                || args
                    .iter_mut()
                    .any(|a| swap_sched_in_expr(&mut a.value, target, new_attrs, is_sched_attr))
        }
        ExprKind::Alloc { size, .. } => swap_sched_in_expr(size, target, new_attrs, is_sched_attr),
        ExprKind::QRegNew {
            dim: ConstDim::Expr(e),
        } => swap_sched_in_expr(e, target, new_attrs, is_sched_attr),
        ExprKind::TensorNew { dims, args, .. } => {
            dims.iter_mut()
                .any(|d| swap_sched_in_expr(d, target, new_attrs, is_sched_attr))
                || args
                    .iter_mut()
                    .any(|a| swap_sched_in_expr(&mut a.value, target, new_attrs, is_sched_attr))
        }
        ExprKind::MpsNew {
            length, chi, args, ..
        } => {
            swap_sched_in_expr(length, target, new_attrs, is_sched_attr)
                || swap_sched_in_expr(chi, target, new_attrs, is_sched_attr)
                || args
                    .iter_mut()
                    .any(|a| swap_sched_in_expr(&mut a.value, target, new_attrs, is_sched_attr))
        }
        _ => false,
    }
}

// ============================================================================
// Graph-IR NodeId -> AST NodeId Resolution
// ============================================================================

/// Resolves a `phase-graph` `GraphNode.id` back to its corresponding pre-order AST `NodeId`
/// so IDs reported by `phasec emit-graph` can be passed directly into `apply_patch`.
pub fn resolve_graph_node_to_ast_id(src: &str, graph_node_id: u32) -> Option<u32> {
    use phase_lexer::Span;

    let tokens = tokenize(0, src).ok()?;
    let mut prog = parse_program(&tokens).ok()?;
    renumber_preorder(&mut prog);
    let hir = check_program(&prog).ok();
    let graph = ast_to_graph_with_hir(&prog, hir.as_ref(), "main");
    let gnode = graph.nodes.get(graph_node_id as usize)?;
    let gspan = graph.spans.get(gnode.span_id as usize)?;

    let mut entries: Vec<(NodeKind, u32, u32, u32)> = Vec::new();

    fn push(out: &mut Vec<(NodeKind, u32, u32, u32)>, kind: NodeKind, span: Span, ast_id: NodeId) {
        out.push((kind, span.start, span.end, ast_id.0));
    }

    fn collect_attrs(out: &mut Vec<(NodeKind, u32, u32, u32)>, attrs: &[Attr]) {
        for a in attrs {
            push(out, NodeKind::Attr, a.span, a.id);
            for arg in &a.args {
                if arg.name.is_some() {
                    push(out, NodeKind::NamedArg, arg.span, arg.id);
                }
                collect_expr(out, &arg.value);
            }
        }
    }

    fn collect_type_expr(out: &mut Vec<(NodeKind, u32, u32, u32)>, ty: &TypeExpr) {
        push(out, NodeKind::TypeRef, ty.span, ty.id);
        match &ty.base {
            BaseType::QReg { dim: ConstDim::Expr(e) } => collect_expr(out, e),
            BaseType::Tensor { dims, .. } => {
                for d in dims {
                    collect_expr(out, d);
                }
            }
            BaseType::Mps { length, chi, .. } => {
                collect_expr(out, length);
                collect_expr(out, chi);
            }
            BaseType::Ref { inner, .. } => {
                if let RefInner::Slice { len: Some(l), .. } = inner.as_ref() {
                    collect_expr(out, l);
                }
            }
            BaseType::Array { len, .. } => collect_expr(out, len),
            _ => {}
        }
    }

    fn collect_pattern(out: &mut Vec<(NodeKind, u32, u32, u32)>, pat: &Pattern) {
        push(out, NodeKind::Pattern, pat.span, pat.id);
        match &pat.kind {
            PatternKind::VariantTuple { patterns, .. } | PatternKind::Tuple(patterns) => {
                for p in patterns {
                    collect_pattern(out, p);
                }
            }
            _ => {}
        }
    }

    fn collect_fn_sig(out: &mut Vec<(NodeKind, u32, u32, u32)>, sig: &FnSig, kind: NodeKind) {
        push(out, kind, sig.span, sig.id);
        for tp in &sig.type_params {
            push(out, NodeKind::TypeParam, tp.span, tp.id);
        }
        for p in &sig.params {
            push(out, NodeKind::Param, p.span, p.id);
            collect_type_expr(out, &p.ty);
        }
        if let Some(r) = &sig.ret_type {
            collect_type_expr(out, r);
        }
    }

    fn collect_block(out: &mut Vec<(NodeKind, u32, u32, u32)>, blk: &Block) {
        push(out, NodeKind::Block, blk.span, blk.id);
        for s in &blk.stmts {
            collect_stmt(out, s);
        }
        if let Some(tail) = &blk.tail {
            collect_tail(out, tail);
        }
    }

    fn collect_stmt(out: &mut Vec<(NodeKind, u32, u32, u32)>, stmt: &Stmt) {
        match stmt {
            Stmt::Tail(t) => collect_tail(out, t),
            Stmt::ParBlock { id, span, attrs, body } => {
                push(out, NodeKind::ParBlock, *span, *id);
                collect_attrs(out, attrs);
                collect_block(out, body);
            }
            Stmt::ParFor {
                id,
                span,
                attrs,
                var_id,
                var_span,
                iter,
                body,
                ..
            } => {
                push(out, NodeKind::ParFor, *span, *id);
                collect_attrs(out, attrs);
                push(out, NodeKind::Binding, *var_span, *var_id);
                collect_expr(out, iter);
                collect_block(out, body);
            }
            Stmt::For {
                id,
                span,
                attrs,
                var_id,
                var_span,
                iter,
                body,
                ..
            } => {
                push(out, NodeKind::For, *span, *id);
                collect_attrs(out, attrs);
                push(out, NodeKind::Binding, *var_span, *var_id);
                collect_expr(out, iter);
                collect_block(out, body);
            }
            Stmt::While { id, span, cond, body } => {
                push(out, NodeKind::While, *span, *id);
                collect_expr(out, cond);
                collect_block(out, body);
            }
            Stmt::Unsafe { id, span, body } => {
                push(out, NodeKind::UnsafeBlock, *span, *id);
                collect_block(out, body);
            }
        }
    }

    fn collect_tail(out: &mut Vec<(NodeKind, u32, u32, u32)>, tail: &TailStmt) {
        match tail {
            TailStmt::Let {
                id,
                span,
                attrs,
                pattern,
                ty,
                init,
                ..
            } => {
                push(out, NodeKind::Let, *span, *id);
                collect_attrs(out, attrs);
                collect_pattern(out, pattern);
                if let Some(t) = ty {
                    collect_type_expr(out, t);
                }
                collect_expr(out, init);
            }
            TailStmt::Assign { id, span, lhs, rhs, .. } => {
                push(out, NodeKind::Assign, *span, *id);
                collect_expr(out, lhs);
                collect_expr(out, rhs);
            }
            TailStmt::Return { id, span, value } => {
                push(out, NodeKind::Return, *span, *id);
                if let Some(v) = value {
                    collect_expr(out, v);
                }
            }
            TailStmt::Break { id, span, value } => {
                push(out, NodeKind::Break, *span, *id);
                if let Some(v) = value {
                    collect_expr(out, v);
                }
            }
            TailStmt::Continue { id, span } => push(out, NodeKind::Continue, *span, *id),
            TailStmt::Invariant { id, span, cond } => {
                push(out, NodeKind::Invariant, *span, *id);
                collect_expr(out, cond);
            }
            TailStmt::Assert { id, span, cond } => {
                push(out, NodeKind::Assert, *span, *id);
                collect_expr(out, cond);
            }
            TailStmt::Expr(e) => collect_expr(out, e),
        }
    }

    fn collect_expr(out: &mut Vec<(NodeKind, u32, u32, u32)>, expr: &Expr) {
        match &expr.kind {
            ExprKind::Block(b) => {
                collect_block(out, b);
                return;
            }
            ExprKind::Literal(_) => push(out, NodeKind::Literal, expr.span, expr.id),
            ExprKind::Path(_) => push(out, NodeKind::PathRef, expr.span, expr.id),
            ExprKind::Unit => push(out, NodeKind::TupleLit, expr.span, expr.id),
            ExprKind::Tuple(es) => {
                push(out, NodeKind::TupleLit, expr.span, expr.id);
                for e in es {
                    collect_expr(out, e);
                }
            }
            ExprKind::Array(es) => {
                push(out, NodeKind::ArrayLit, expr.span, expr.id);
                for e in es {
                    collect_expr(out, e);
                }
            }
            ExprKind::Region { body, .. } => {
                push(out, NodeKind::Region, expr.span, expr.id);
                collect_block(out, body);
            }
            ExprKind::Alloc { ty, size, .. } => {
                push(out, NodeKind::Alloc, expr.span, expr.id);
                collect_type_expr(out, ty);
                collect_expr(out, size);
            }
            ExprKind::QRegNew { dim } => {
                push(out, NodeKind::QRegNew, expr.span, expr.id);
                if let ConstDim::Expr(e) = dim {
                    collect_expr(out, e);
                }
            }
            ExprKind::TensorNew { elem_ty, dims, args } => {
                push(out, NodeKind::TensorNew, expr.span, expr.id);
                collect_type_expr(out, elem_ty);
                for d in dims {
                    collect_expr(out, d);
                }
                for a in args {
                    if a.name.is_some() {
                        push(out, NodeKind::NamedArg, a.span, a.id);
                    }
                    collect_expr(out, &a.value);
                }
            }
            ExprKind::MpsNew { elem_ty, length, chi, args } => {
                push(out, NodeKind::MpsNew, expr.span, expr.id);
                collect_type_expr(out, elem_ty);
                collect_expr(out, length);
                collect_expr(out, chi);
                for a in args {
                    if a.name.is_some() {
                        push(out, NodeKind::NamedArg, a.span, a.id);
                    }
                    collect_expr(out, &a.value);
                }
            }
            ExprKind::TensorContract { terms, .. } => {
                push(out, NodeKind::TensorContract, expr.span, expr.id);
                for t in terms {
                    push(out, NodeKind::ContractTerm, t.span, t.id);
                }
            }
            ExprKind::Unary { expr: inner, .. } => {
                push(out, NodeKind::UnaryOp, expr.span, expr.id);
                collect_expr(out, inner);
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                push(out, NodeKind::BinaryOp, expr.span, expr.id);
                collect_expr(out, lhs);
                collect_expr(out, rhs);
            }
            ExprKind::Range { start, end, .. } => {
                push(out, NodeKind::Range, expr.span, expr.id);
                collect_expr(out, start);
                collect_expr(out, end);
            }
            ExprKind::Cast { expr: inner, .. } => {
                push(out, NodeKind::Cast, expr.span, expr.id);
                collect_expr(out, inner);
            }
            ExprKind::FieldAccess { target, .. } => {
                push(out, NodeKind::FieldAccess, expr.span, expr.id);
                collect_expr(out, target);
            }
            ExprKind::Index { target, indices } => {
                push(out, NodeKind::Index, expr.span, expr.id);
                collect_expr(out, target);
                for idx in indices {
                    collect_expr(out, idx);
                }
            }
            ExprKind::Call { callee, args, .. } => {
                push(out, NodeKind::Call, expr.span, expr.id);
                collect_expr(out, callee);
                for a in args {
                    if a.name.is_some() {
                        push(out, NodeKind::NamedArg, a.span, a.id);
                    }
                    collect_expr(out, &a.value);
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
                        collect_expr(out, cur);
                        break;
                    };
                    push(out, NodeKind::If, cur.span, cur.id);
                    collect_expr(out, cond);
                    collect_block(out, then_block);
                    match else_branch {
                        Some(ElseBranch::Block(b)) => {
                            collect_block(out, b);
                            break;
                        }
                        Some(ElseBranch::If(e)) => cur = e,
                        None => break,
                    }
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                push(out, NodeKind::Match, expr.span, expr.id);
                collect_expr(out, scrutinee);
                for arm in arms {
                    push(out, NodeKind::MatchArm, arm.span, arm.id);
                    collect_pattern(out, &arm.pattern);
                    collect_expr(out, &arm.body);
                }
            }
            ExprKind::ParReduce {
                init,
                var_id,
                var_span,
                iter,
                body,
                ..
            } => {
                push(out, NodeKind::ParReduce, expr.span, expr.id);
                collect_expr(out, init);
                push(out, NodeKind::Binding, *var_span, *var_id);
                collect_expr(out, iter);
                collect_block(out, body);
            }
            ExprKind::Closure { body, .. } => {
                push(out, NodeKind::Closure, expr.span, expr.id);
                collect_expr(out, body);
            }
        }
    }

    push(&mut entries, NodeKind::Program, prog.span, prog.id);
    for item in &prog.items {
        match &item.body {
            ItemBody::Mod { .. } => {
                push(&mut entries, NodeKind::Mod, item.span, item.id);
                collect_attrs(&mut entries, &item.attrs);
            }
            ItemBody::Use(_) => {
                push(&mut entries, NodeKind::Use, item.span, item.id);
                collect_attrs(&mut entries, &item.attrs);
            }
            ItemBody::Const { ty, value, .. } => {
                push(&mut entries, NodeKind::Const, item.span, item.id);
                collect_attrs(&mut entries, &item.attrs);
                collect_type_expr(&mut entries, ty);
                collect_expr(&mut entries, value);
            }
            ItemBody::TypeAlias { type_params, ty, .. } => {
                push(&mut entries, NodeKind::TypeAlias, item.span, item.id);
                collect_attrs(&mut entries, &item.attrs);
                for tp in type_params {
                    push(&mut entries, NodeKind::TypeParam, tp.span, tp.id);
                }
                collect_type_expr(&mut entries, ty);
            }
            ItemBody::Struct(s) => {
                push(&mut entries, NodeKind::StructDecl, item.span, item.id);
                collect_attrs(&mut entries, &item.attrs);
                for tp in &s.type_params {
                    push(&mut entries, NodeKind::TypeParam, tp.span, tp.id);
                }
                for f in &s.fields {
                    push(&mut entries, NodeKind::FieldDecl, f.span, f.id);
                    collect_attrs(&mut entries, &f.attrs);
                    collect_type_expr(&mut entries, &f.ty);
                }
            }
            ItemBody::SoaTable(s) => {
                push(&mut entries, NodeKind::SoaTableDecl, item.span, item.id);
                collect_attrs(&mut entries, &item.attrs);
                for tp in &s.type_params {
                    push(&mut entries, NodeKind::TypeParam, tp.span, tp.id);
                }
                for f in &s.fields {
                    push(&mut entries, NodeKind::FieldDecl, f.span, f.id);
                    collect_type_expr(&mut entries, &f.ty);
                }
            }
            ItemBody::Enum(e) => {
                push(&mut entries, NodeKind::EnumDecl, item.span, item.id);
                collect_attrs(&mut entries, &item.attrs);
                for tp in &e.type_params {
                    push(&mut entries, NodeKind::TypeParam, tp.span, tp.id);
                }
                for v in &e.variants {
                    push(&mut entries, NodeKind::VariantDecl, v.span, v.id);
                    for p in &v.payload {
                        collect_type_expr(&mut entries, p);
                    }
                }
            }
            ItemBody::Fn(f) => {
                collect_fn_sig(&mut entries, &f.sig, NodeKind::FnDecl);
                push(&mut entries, NodeKind::FnDecl, item.span, f.sig.id);
                collect_attrs(&mut entries, &item.attrs);
                for cl in &f.contracts {
                    let ck = match cl.kind {
                        ContractKind::Requires => NodeKind::ContractRequires,
                        ContractKind::Ensures => NodeKind::ContractEnsures,
                    };
                    push(&mut entries, ck, cl.span, cl.id);
                    collect_expr(&mut entries, &cl.expr);
                }
                collect_block(&mut entries, &f.body);
            }
            ItemBody::QKernel(q) => {
                push(&mut entries, NodeKind::QKernelDecl, item.span, q.id);
                push(&mut entries, NodeKind::QKernelDecl, q.span, q.id);
                collect_attrs(&mut entries, &item.attrs);
                for p in &q.params {
                    push(&mut entries, NodeKind::Param, p.span, p.id);
                    collect_type_expr(&mut entries, &p.ty);
                }
                if let Some(r) = &q.ret_type {
                    collect_type_expr(&mut entries, r);
                }
                for cl in &q.contracts {
                    let ck = match cl.kind {
                        ContractKind::Requires => NodeKind::ContractRequires,
                        ContractKind::Ensures => NodeKind::ContractEnsures,
                    };
                    push(&mut entries, ck, cl.span, cl.id);
                    collect_expr(&mut entries, &cl.expr);
                }
                collect_block(&mut entries, &q.body);
            }
            ItemBody::Extern(ext) => {
                push(&mut entries, NodeKind::ExternDecl, item.span, item.id);
                collect_attrs(&mut entries, &item.attrs);
                for sig in &ext.sigs {
                    collect_fn_sig(&mut entries, sig, NodeKind::ExternFn);
                }
            }
        }
    }

    let key = (gnode.kind, gspan.start_byte, gspan.end_byte);
    let target_occ = graph.nodes[..=graph_node_id as usize]
        .iter()
        .filter(|n| {
            let sp = &graph.spans[n.span_id as usize];
            n.kind == key.0 && sp.start_byte == key.1 && sp.end_byte == key.2
        })
        .count();

    entries
        .iter()
        .filter(|&&(k, s, e, _)| k == key.0 && s == key.1 && e == key.2)
        .nth(target_occ.saturating_sub(1))
        .map(|&(_, _, _, id)| id)
}

// ============================================================================
// PHPT Binary `.phir` Patch Codec (20-24 B wire patches + Castagnoli CRC-32C)
// ============================================================================

/// Castagnoli CRC-32C (`"123456789" -> 0xE3069283`).
pub fn crc32c(data: &[u8]) -> u32 {
    phase_graph::crc32c(data)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum PhptOpTag {
    ReplaceNode = 1,
    InsertAttr = 2,
    DeleteNode = 3,
    SwapSchedule = 4,
    AddContract = 5,
}

impl PhptOpTag {
    fn from_u8(v: u8) -> Result<Self, PatchError> {
        match v {
            1 => Ok(Self::ReplaceNode),
            2 => Ok(Self::InsertAttr),
            3 => Ok(Self::DeleteNode),
            4 => Ok(Self::SwapSchedule),
            5 => Ok(Self::AddContract),
            _ => Err(PatchError::InvalidPhpt(format!("unknown PHPT op_tag {v}"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PhptPatch {
    ReplaceNode {
        node_id: u32,
        new_flags: u32,
        new_imm_u64_lo: u32,
    },
    InsertAttr {
        node_id: u32,
        attr_code: u16,
        arg0: u16,
        arg1: u16,
    },
    DeleteNode {
        node_id: u32,
        delete_flags: u32,
    },
    SwapSchedule {
        node_id: u32,
        schedule: ScheduleConfig,
    },
    SwapScheduleFastMath {
        node_id: u32,
        schedule: ScheduleConfig,
    },
    AddContract {
        node_id: u32,
        kind: ContractKind,
        predicate_tag: u32,
    },
}

impl PhptPatch {
    pub fn node_id(&self) -> u32 {
        match *self {
            Self::ReplaceNode { node_id, .. }
            | Self::InsertAttr { node_id, .. }
            | Self::DeleteNode { node_id, .. }
            | Self::SwapSchedule { node_id, .. }
            | Self::SwapScheduleFastMath { node_id, .. }
            | Self::AddContract { node_id, .. } => node_id,
        }
    }
}

/// Encodes the canonical 23-byte `PHPT` schedule wire patch.
pub fn encode_phpt(node_id: u32, cfg: &ScheduleConfig) -> Vec<u8> {
    encode_phpt_patch(&PhptPatch::SwapSchedule {
        node_id,
        schedule: *cfg,
    })
}

/// Decodes and validates a 23-byte `PHPT` schedule wire patch.
pub fn decode_phpt(bytes: &[u8]) -> Result<(u32, ScheduleConfig), PatchError> {
    match decode_phpt_patch(bytes)? {
        PhptPatch::SwapSchedule { node_id, schedule } => Ok((node_id, schedule)),
        other => Err(PatchError::InvalidPhpt(format!(
            "expected SwapSchedule PHPT patch, got {other:?}"
        ))),
    }
}

/// Encodes any `PhptPatch` into a compact 20–24 B `PHPT` wire packet with Castagnoli CRC-32C.
pub fn encode_phpt_patch(patch: &PhptPatch) -> Vec<u8> {
    let mut buf = Vec::with_capacity(24);
    buf.extend_from_slice(b"PHPT");
    buf.push(1u8); // version = 1
    match *patch {
        PhptPatch::ReplaceNode {
            node_id,
            new_flags,
            new_imm_u64_lo,
        } => {
            buf.push(PhptOpTag::ReplaceNode as u8);
            buf.extend_from_slice(&node_id.to_le_bytes());
            buf.extend_from_slice(&8u16.to_le_bytes());
            buf.extend_from_slice(&new_flags.to_le_bytes());
            buf.extend_from_slice(&new_imm_u64_lo.to_le_bytes());
        }
        PhptPatch::InsertAttr {
            node_id,
            attr_code,
            arg0,
            arg1,
        } => {
            buf.push(PhptOpTag::InsertAttr as u8);
            buf.extend_from_slice(&node_id.to_le_bytes());
            buf.extend_from_slice(&6u16.to_le_bytes());
            buf.extend_from_slice(&attr_code.to_le_bytes());
            buf.extend_from_slice(&arg0.to_le_bytes());
            buf.extend_from_slice(&arg1.to_le_bytes());
        }
        PhptPatch::DeleteNode {
            node_id,
            delete_flags,
        } => {
            buf.push(PhptOpTag::DeleteNode as u8);
            buf.extend_from_slice(&node_id.to_le_bytes());
            buf.extend_from_slice(&4u16.to_le_bytes());
            buf.extend_from_slice(&delete_flags.to_le_bytes());
        }
        PhptPatch::SwapSchedule { node_id, schedule } => {
            buf.push(PhptOpTag::SwapSchedule as u8);
            buf.extend_from_slice(&node_id.to_le_bytes());
            buf.extend_from_slice(&7u16.to_le_bytes());
            buf.push(schedule.backend as u8);
            buf.extend_from_slice(&schedule.tile.to_le_bytes());
            buf.push(schedule.unroll);
            buf.push(schedule.soa_fuse);
            buf.push(u8::from(schedule.requires_assume));
            buf.push(u8::from(schedule.faulty_inject));
        }
        PhptPatch::SwapScheduleFastMath { node_id, schedule } => {
            buf.push(PhptOpTag::SwapSchedule as u8);
            buf.extend_from_slice(&node_id.to_le_bytes());
            buf.extend_from_slice(&7u16.to_le_bytes());
            buf.push(schedule.backend as u8);
            buf.extend_from_slice(&schedule.tile.to_le_bytes());
            buf.push(schedule.unroll);
            buf.push(schedule.soa_fuse);
            buf.push(u8::from(schedule.requires_assume) | 0x02);
            buf.push(u8::from(schedule.faulty_inject));
        }
        PhptPatch::AddContract {
            node_id,
            kind,
            predicate_tag,
        } => {
            buf.push(PhptOpTag::AddContract as u8);
            buf.extend_from_slice(&node_id.to_le_bytes());
            buf.extend_from_slice(&6u16.to_le_bytes());
            buf.push(match kind {
                ContractKind::Requires => 0,
                ContractKind::Ensures => 1,
            });
            buf.push(0u8);
            buf.extend_from_slice(&predicate_tag.to_le_bytes());
        }
    }
    let crc = crc32c(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());
    buf
}

/// Decodes and strictly validates any 20–24 B `PHPT` binary patch.
pub fn decode_phpt_patch(bytes: &[u8]) -> Result<PhptPatch, PatchError> {
    if bytes.len() < 20 || bytes.len() > 24 {
        return Err(PatchError::InvalidPhpt(format!(
            "invalid PHPT packet length {} (expected 20..=24)",
            bytes.len()
        )));
    }
    if &bytes[0..4] != b"PHPT" {
        return Err(PatchError::InvalidPhpt("bad PHPT magic".into()));
    }
    if bytes[4] != 1 {
        return Err(PatchError::InvalidPhpt(format!(
            "unsupported PHPT version {}",
            bytes[4]
        )));
    }
    let body_len = bytes.len() - 4;
    let expected_crc = u32::from_le_bytes(bytes[body_len..].try_into().unwrap());
    let actual_crc = crc32c(&bytes[..body_len]);
    if actual_crc != expected_crc {
        return Err(PatchError::InvalidPhpt(format!(
            "PHPT CRC-32C mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
        )));
    }

    let op_tag = PhptOpTag::from_u8(bytes[5])?;
    let node_id = u32::from_le_bytes(bytes[6..10].try_into().unwrap());
    let payload_len = u16::from_le_bytes(bytes[10..12].try_into().unwrap()) as usize;
    if 12 + payload_len != body_len {
        return Err(PatchError::InvalidPhpt(format!(
            "PHPT payload_len {payload_len} does not match packet size {}",
            bytes.len()
        )));
    }
    let payload = &bytes[12..body_len];

    match op_tag {
        PhptOpTag::ReplaceNode => {
            if payload.len() != 8 {
                return Err(PatchError::InvalidPhpt("ReplaceNode payload must be 8B".into()));
            }
            let new_flags = u32::from_le_bytes(payload[0..4].try_into().unwrap());
            let new_imm_u64_lo = u32::from_le_bytes(payload[4..8].try_into().unwrap());
            Ok(PhptPatch::ReplaceNode {
                node_id,
                new_flags,
                new_imm_u64_lo,
            })
        }
        PhptOpTag::InsertAttr => {
            if payload.len() != 6 {
                return Err(PatchError::InvalidPhpt("InsertAttr payload must be 6B".into()));
            }
            let attr_code = u16::from_le_bytes(payload[0..2].try_into().unwrap());
            let arg0 = u16::from_le_bytes(payload[2..4].try_into().unwrap());
            let arg1 = u16::from_le_bytes(payload[4..6].try_into().unwrap());
            if attr_code == 0 {
                return Err(PatchError::InvalidPhpt("attr_code must be non-zero".into()));
            }
            Ok(PhptPatch::InsertAttr {
                node_id,
                attr_code,
                arg0,
                arg1,
            })
        }
        PhptOpTag::DeleteNode => {
            if payload.len() != 4 {
                return Err(PatchError::InvalidPhpt("DeleteNode payload must be 4B".into()));
            }
            let delete_flags = u32::from_le_bytes(payload[0..4].try_into().unwrap());
            Ok(PhptPatch::DeleteNode {
                node_id,
                delete_flags,
            })
        }
        PhptOpTag::SwapSchedule => {
            if payload.len() != 7 {
                return Err(PatchError::InvalidPhpt(
                    "SwapSchedule payload must be 7B".into(),
                ));
            }
            let backend = BackendKind::from_u8(payload[0])
                .ok_or_else(|| PatchError::InvalidPhpt(format!("unknown backend {}", payload[0])))?;
            let tile = u16::from_le_bytes(payload[1..3].try_into().unwrap());
            if tile == 0 || tile > 1023 {
                return Err(PatchError::InvalidPhpt(format!(
                    "invalid tile {tile} (must be 1..=1023 to fit 10-bit GraphNode.flags packing)"
                )));
            }
            let unroll = payload[3];
            if !matches!(unroll, 1 | 2 | 4) {
                return Err(PatchError::InvalidPhpt(format!(
                    "invalid unroll {unroll} (must be 1, 2, or 4)"
                )));
            }
            let soa_fuse = payload[4];
            if soa_fuse > 3 {
                return Err(PatchError::InvalidPhpt(format!(
                    "invalid soa_fuse {soa_fuse} (must be 0..=3)"
                )));
            }
            if payload[5] > 3 || payload[6] > 1 {
                return Err(PatchError::InvalidPhpt("invalid PHPT boolean flag".into()));
            }
            let sched = ScheduleConfig {
                backend,
                tile,
                unroll,
                soa_fuse,
                requires_assume: (payload[5] & 0x01) != 0,
                faulty_inject: payload[6] != 0,
            };
            if (payload[5] & 0x02) != 0 {
                Ok(PhptPatch::SwapScheduleFastMath {
                    node_id,
                    schedule: sched,
                })
            } else {
                Ok(PhptPatch::SwapSchedule {
                    node_id,
                    schedule: sched,
                })
            }
        }
        PhptOpTag::AddContract => {
            if payload.len() != 6 {
                return Err(PatchError::InvalidPhpt("AddContract payload must be 6B".into()));
            }
            let kind = match payload[0] {
                0 => ContractKind::Requires,
                1 => ContractKind::Ensures,
                k => {
                    return Err(PatchError::InvalidPhpt(format!(
                        "invalid contract kind {k}"
                    )));
                }
            };
            if payload[1] != 0 {
                return Err(PatchError::InvalidPhpt("reserved contract byte must be 0".into()));
            }
            let predicate_tag = u32::from_le_bytes(payload[2..6].try_into().unwrap());
            Ok(PhptPatch::AddContract {
                node_id,
                kind,
                predicate_tag,
            })
        }
    }
}

/// Applies a decoded & CRC-32C-verified `PHPT` patch transactionally to a `GraphIr`.
pub fn apply_phpt(ir: &mut GraphIr, bytes: &[u8]) -> Result<PhptPatch, PatchError> {
    let patch = decode_phpt_patch(bytes)?;
    let nid = patch.node_id() as usize;
    if nid >= ir.nodes.len() {
        return Err(PatchError::TargetNotFound(format!(
            "PHPT node_id {nid} out of bounds (nodes.len() = {})",
            ir.nodes.len()
        )));
    }
    let snapshot = ir.nodes[nid].clone();
    match patch {
        PhptPatch::ReplaceNode {
            new_flags,
            new_imm_u64_lo,
            ..
        } => {
            ir.nodes[nid].flags = new_flags;
            ir.nodes[nid].imm_u64 = Some(new_imm_u64_lo as u64);
        }
        PhptPatch::SwapSchedule { schedule, .. }
        | PhptPatch::SwapScheduleFastMath { schedule, .. } => {
            if !matches!(
                ir.nodes[nid].kind,
                NodeKind::FnDecl | NodeKind::ParFor | NodeKind::ParReduce | NodeKind::ParBlock | NodeKind::For
            ) {
                ir.nodes[nid] = snapshot;
                return Err(PatchError::InvalidPhpt(format!(
                    "node {nid} ({:?}) cannot hold schedule",
                    ir.nodes[nid].kind
                )));
            }
            // Encode compact schedule tag in flags bits [1..16] and [17..23] strictly avoiding
            // bit 0 (`is_pub` on `NodeKind::FnDecl`) and bit 16 (`FLAG_SUBSPAN` on `FnDecl`):
            //   bit      0 : preserved (`is_pub` on `FnDecl`)
            //   bits  1..5 : backend (4 bits, 0..=7)
            //   bits  5..15: tile (10 bits, 1..=1023)
            //   bit     15 : requires_assume (1 bit)
            //   bit     16 : preserved (`FLAG_SUBSPAN` on `FnDecl`)
            //   bits 17..20: unroll (3 bits: 1, 2, 4 -> avoids bit 16 cleanly)
            //   bits 20..22: soa_fuse (2 bits: 0..=3)
            //   bit     22 : schedule-applied marker
            // Do NOT overwrite `ir.nodes[nid].aux_str`, which holds `FnSig.in_region` on
            // `NodeKind::FnDecl` (`phase-graph/src/lib.rs`), preserving `graph_to_ast` fidelity.
            const PRESERVE_MASK: u32 = 1 | (1 << 16);
            let packed = (((schedule.backend as u32) & 0xF) << 1)
                | (((schedule.tile as u32) & 0x3FF) << 5)
                | (u32::from(schedule.requires_assume) << 15)
                | (((schedule.unroll as u32) & 0x7) << 17)
                | (((schedule.soa_fuse as u32) & 0x3) << 20)
                | (1 << 22);
            ir.nodes[nid].flags =
                (ir.nodes[nid].flags & PRESERVE_MASK) | (packed & !PRESERVE_MASK);
        }
        PhptPatch::InsertAttr {
            attr_code,
            arg0,
            arg1,
            ..
        } => {
            let label = format!("attr:{attr_code}:{arg0}:{arg1}");
            let s_id = ir.strings.len() as u32;
            ir.strings.push(label);
            // Preserve semantic `aux_str` fields (e.g. `FnDecl`/`QKernelDecl` `in_region`,
            // `Use` group, `ExternDecl` ABI, `Literal` suffix, `TensorContract` indices).
            if !node_kind_uses_semantic_aux_str(ir.nodes[nid].kind) {
                ir.nodes[nid].aux_str = Some(s_id);
            }
        }
        PhptPatch::DeleteNode { delete_flags, .. } => {
            ir.nodes[nid].flags |= delete_flags | 0x8000_0000;
        }
        PhptPatch::AddContract {
            kind,
            predicate_tag,
            ..
        } => {
            let label = format!("contract:{kind:?}:{predicate_tag}");
            let s_id = ir.strings.len() as u32;
            ir.strings.push(label);
            if !node_kind_uses_semantic_aux_str(ir.nodes[nid].kind) {
                ir.nodes[nid].aux_str = Some(s_id);
            }
        }
    }
    Ok(patch)
}

fn node_kind_uses_semantic_aux_str(kind: NodeKind) -> bool {
    matches!(
        kind,
        NodeKind::FnDecl
            | NodeKind::QKernelDecl
            | NodeKind::Use
            | NodeKind::ExternDecl
            | NodeKind::Literal
            | NodeKind::TensorContract
            | NodeKind::ContractTerm
            | NodeKind::TypeParam
            | NodeKind::Pattern
    )
}

// ============================================================================
// Self-Contained Source-Payload PHPT Codec (Bit 0x80 on op_tag + CRC-32C)
// ============================================================================

const PHPT_FLAG_SOURCE_PAYLOAD: u8 = 0x80;
const PHPT_TAG_INSERT_NODE: u8 = 6;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhptSourcePatch {
    pub op_tag: u8,
    pub target_id: Option<u32>,
    pub target_fn: Option<String>,
    pub position: InsertPosition,
    pub contract_kind: PatchContractKind,
    pub payload_src: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodedPhpt {
    Compact(PhptPatch),
    Source(PhptSourcePatch),
}

impl PhptSourcePatch {
    pub fn from_patch_op(op: &PatchOp) -> Self {
        match op {
            PatchOp::ReplaceNode {
                target_id,
                target_fn,
                replacement_src,
            } => Self {
                op_tag: PhptOpTag::ReplaceNode as u8,
                target_id: *target_id,
                target_fn: target_fn.clone(),
                position: InsertPosition::Before,
                contract_kind: PatchContractKind::Requires,
                payload_src: replacement_src.clone(),
            },
            PatchOp::InsertNode {
                target_id,
                target_fn,
                position,
                node_src,
            } => Self {
                op_tag: PHPT_TAG_INSERT_NODE,
                target_id: *target_id,
                target_fn: target_fn.clone(),
                position: *position,
                contract_kind: PatchContractKind::Requires,
                payload_src: node_src.clone(),
            },
            PatchOp::DeleteNode {
                target_id,
                target_fn,
            } => Self {
                op_tag: PhptOpTag::DeleteNode as u8,
                target_id: *target_id,
                target_fn: target_fn.clone(),
                position: InsertPosition::Before,
                contract_kind: PatchContractKind::Requires,
                payload_src: String::new(),
            },
            PatchOp::InsertAttr {
                target_id,
                target_fn,
                attr_src,
            } => Self {
                op_tag: PhptOpTag::InsertAttr as u8,
                target_id: *target_id,
                target_fn: target_fn.clone(),
                position: InsertPosition::Before,
                contract_kind: PatchContractKind::Requires,
                payload_src: attr_src.clone(),
            },
            PatchOp::SwapSchedule {
                target_id,
                target_fn,
                attrs,
            } => Self {
                op_tag: PhptOpTag::SwapSchedule as u8,
                target_id: *target_id,
                target_fn: target_fn.clone(),
                position: InsertPosition::Before,
                contract_kind: PatchContractKind::Requires,
                payload_src: attrs.join("\n"),
            },
            PatchOp::AddContract {
                target_fn,
                kind,
                expr_src,
            } => Self {
                op_tag: PhptOpTag::AddContract as u8,
                target_id: None,
                target_fn: Some(target_fn.clone()),
                position: InsertPosition::Before,
                contract_kind: *kind,
                payload_src: expr_src.clone(),
            },
        }
    }

    pub fn to_patch_op(&self) -> Result<PatchOp, PatchError> {
        match self.op_tag {
            1 => Ok(PatchOp::ReplaceNode {
                target_id: self.target_id,
                target_fn: self.target_fn.clone(),
                replacement_src: self.payload_src.clone(),
            }),
            2 => Ok(PatchOp::InsertAttr {
                target_id: self.target_id,
                target_fn: self.target_fn.clone(),
                attr_src: self.payload_src.clone(),
            }),
            3 => Ok(PatchOp::DeleteNode {
                target_id: self.target_id,
                target_fn: self.target_fn.clone(),
            }),
            4 => {
                let attrs: Vec<String> = self
                    .payload_src
                    .lines()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty())
                    .collect();
                Ok(PatchOp::SwapSchedule {
                    target_id: self.target_id,
                    target_fn: self.target_fn.clone(),
                    attrs,
                })
            }
            5 => {
                let fn_name = self.target_fn.clone().ok_or_else(|| {
                    PatchError::InvalidPhpt("AddContract PHPT packet missing target_fn".into())
                })?;
                Ok(PatchOp::AddContract {
                    target_fn: fn_name,
                    kind: self.contract_kind,
                    expr_src: self.payload_src.clone(),
                })
            }
            6 => Ok(PatchOp::InsertNode {
                target_id: self.target_id,
                target_fn: self.target_fn.clone(),
                position: self.position,
                node_src: self.payload_src.clone(),
            }),
            other => Err(PatchError::InvalidPhpt(format!(
                "unknown PHPT source op_tag {other}"
            ))),
        }
    }
}

pub fn encode_phpt_op(op: &PatchOp) -> Result<Vec<u8>, PatchError> {
    encode_phpt_source(&PhptSourcePatch::from_patch_op(op))
}

pub fn encode_phpt_source(patch: &PhptSourcePatch) -> Result<Vec<u8>, PatchError> {
    if !(1..=6).contains(&patch.op_tag) {
        return Err(PatchError::InvalidPhpt(format!(
            "invalid PHPT source op_tag {}",
            patch.op_tag
        )));
    }
    let fn_bytes = patch.target_fn.as_deref().unwrap_or("").as_bytes();
    let src_bytes = patch.payload_src.as_bytes();
    let payload_len = 1usize + 2usize + fn_bytes.len() + src_bytes.len();
    if fn_bytes.len() > u16::MAX as usize || payload_len > u16::MAX as usize {
        return Err(PatchError::InvalidPhpt(
            "PHPT source payload exceeds u16::MAX wire limit".into(),
        ));
    }

    let mut buf = Vec::with_capacity(12 + payload_len + 4);
    buf.extend_from_slice(b"PHPT");
    buf.push(1u8);
    buf.push(patch.op_tag | PHPT_FLAG_SOURCE_PAYLOAD);
    buf.extend_from_slice(&patch.target_id.unwrap_or(0).to_le_bytes());
    buf.extend_from_slice(&(payload_len as u16).to_le_bytes());

    let pos_code: u8 = match patch.position {
        InsertPosition::Before => 0,
        InsertPosition::After => 1,
        InsertPosition::FirstInBlock => 2,
        InsertPosition::LastInBlock => 3,
        InsertPosition::TopLevel => 4,
    };
    let ck_code: u8 = match patch.contract_kind {
        PatchContractKind::Requires => 0,
        PatchContractKind::Ensures => 1,
    };
    let flags: u8 = (pos_code & 0x07)
        | ((ck_code & 0x01) << 3)
        | if patch.target_id.is_some() { 0x80 } else { 0x00 };
    buf.push(flags);
    buf.extend_from_slice(&(fn_bytes.len() as u16).to_le_bytes());
    buf.extend_from_slice(fn_bytes);
    buf.extend_from_slice(src_bytes);

    let crc = crc32c(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());
    Ok(buf)
}

pub fn decode_phpt_source(bytes: &[u8]) -> Result<PhptSourcePatch, PatchError> {
    if bytes.len() < 19 {
        return Err(PatchError::InvalidPhpt(format!(
            "PHPT source packet too short: {} bytes",
            bytes.len()
        )));
    }
    if &bytes[0..4] != b"PHPT" {
        return Err(PatchError::InvalidPhpt("bad PHPT magic".into()));
    }
    if bytes[4] != 1 {
        return Err(PatchError::InvalidPhpt(format!(
            "unsupported PHPT version {}",
            bytes[4]
        )));
    }
    let body_len = bytes.len() - 4;
    let expected_crc = u32::from_le_bytes(bytes[body_len..].try_into().unwrap());
    let actual_crc = crc32c(&bytes[..body_len]);
    if actual_crc != expected_crc {
        return Err(PatchError::InvalidPhpt(format!(
            "PHPT CRC-32C mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
        )));
    }
    let raw_tag = bytes[5];
    if (raw_tag & PHPT_FLAG_SOURCE_PAYLOAD) == 0 {
        return Err(PatchError::InvalidPhpt(
            "expected source-payload PHPT packet (missing 0x80 flag)".into(),
        ));
    }
    let op_tag = raw_tag & !PHPT_FLAG_SOURCE_PAYLOAD;
    if !(1..=6).contains(&op_tag) {
        return Err(PatchError::InvalidPhpt(format!(
            "unknown PHPT source op_tag {op_tag}"
        )));
    }
    let raw_nid = u32::from_le_bytes(bytes[6..10].try_into().unwrap());
    let payload_len = u16::from_le_bytes(bytes[10..12].try_into().unwrap()) as usize;
    if 12 + payload_len != body_len || payload_len < 3 {
        return Err(PatchError::InvalidPhpt(format!(
            "PHPT source payload_len {payload_len} invalid for {} byte packet",
            bytes.len()
        )));
    }
    let payload = &bytes[12..body_len];
    let flags = payload[0];
    if (flags & 0x70) != 0 {
        return Err(PatchError::InvalidPhpt("non-zero reserved PHPT flags".into()));
    }
    let position = match flags & 0x07 {
        0 => InsertPosition::Before,
        1 => InsertPosition::After,
        2 => InsertPosition::FirstInBlock,
        3 => InsertPosition::LastInBlock,
        4 => InsertPosition::TopLevel,
        p => return Err(PatchError::InvalidPhpt(format!("invalid insert position {p}"))),
    };
    let contract_kind = match (flags >> 3) & 0x01 {
        0 => PatchContractKind::Requires,
        _ => PatchContractKind::Ensures,
    };
    let target_id = if (flags & 0x80) != 0 {
        Some(raw_nid)
    } else {
        if raw_nid != 0 {
            return Err(PatchError::InvalidPhpt(
                "non-zero node_id with unset has_target_id flag".into(),
            ));
        }
        None
    };

    let fn_len = u16::from_le_bytes(payload[1..3].try_into().unwrap()) as usize;
    if 3 + fn_len > payload.len() {
        return Err(PatchError::InvalidPhpt("PHPT fn_len out of bounds".into()));
    }
    let fn_str = std::str::from_utf8(&payload[3..3 + fn_len])
        .map_err(|_| PatchError::InvalidPhpt("invalid UTF-8 in target_fn".into()))?;
    let target_fn = if fn_str.is_empty() {
        None
    } else {
        Some(fn_str.to_string())
    };
    let payload_src = std::str::from_utf8(&payload[3 + fn_len..])
        .map_err(|_| PatchError::InvalidPhpt("invalid UTF-8 in payload_src".into()))?
        .to_string();

    Ok(PhptSourcePatch {
        op_tag,
        target_id,
        target_fn,
        position,
        contract_kind,
        payload_src,
    })
}

pub fn decode_phpt_any(bytes: &[u8]) -> Result<DecodedPhpt, PatchError> {
    if bytes.len() < 16 {
        return Err(PatchError::InvalidPhpt(format!(
            "PHPT packet too short: {} bytes",
            bytes.len()
        )));
    }
    if (bytes[5] & PHPT_FLAG_SOURCE_PAYLOAD) != 0 {
        Ok(DecodedPhpt::Source(decode_phpt_source(bytes)?))
    } else {
        Ok(DecodedPhpt::Compact(decode_phpt_patch(bytes)?))
    }
}

pub fn apply_phpt_source(
    src: &str,
    module_name: Option<&str>,
    bytes: &[u8],
) -> Result<PatchResult, PatchError> {
    let op = match decode_phpt_any(bytes)? {
        DecodedPhpt::Source(sp) => sp.to_patch_op()?,
        DecodedPhpt::Compact(cp) => match cp {
            PhptPatch::SwapSchedule { node_id, schedule } => PatchOp::SwapSchedule {
                target_id: resolve_graph_node_to_ast_id(src, node_id).or(Some(node_id)),
                target_fn: None,
                attrs: schedule.to_phase_attrs(),
            },
            PhptPatch::SwapScheduleFastMath { node_id, schedule } => {
                let mut attrs = schedule.to_phase_attrs();
                attrs.push("#fast_math".to_string());
                PatchOp::SwapSchedule {
                    target_id: resolve_graph_node_to_ast_id(src, node_id).or(Some(node_id)),
                    target_fn: None,
                    attrs,
                }
            }
            PhptPatch::DeleteNode { node_id, .. } => PatchOp::DeleteNode {
                target_id: resolve_graph_node_to_ast_id(src, node_id).or(Some(node_id)),
                target_fn: None,
            },
            other => {
                return Err(PatchError::InvalidPhpt(format!(
                    "compact PHPT {other:?} requires source payload for source-level application"
                )));
            }
        },
    };
    apply_patch(
        src,
        &PatchRequest {
            module_name: module_name.map(ToString::to_string),
            ops: vec![op],
        },
    )
}
