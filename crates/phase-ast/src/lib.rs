use phase_lexer::Span;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Default)]
pub struct NodeId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Mode {
    Copy,
    Aff,
    Lin,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Program {
    pub id: NodeId,
    pub span: Span,
    pub items: Vec<Item>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Item {
    pub id: NodeId,
    pub span: Span,
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub body: ItemBody,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Attr {
    pub id: NodeId,
    pub span: Span,
    pub name: String,
    pub args: Vec<Arg>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ItemBody {
    Mod {
        name: String,
    },
    Use(UsePath),
    Const {
        name: String,
        ty: TypeExpr,
        value: Expr,
    },
    TypeAlias {
        name: String,
        type_params: Vec<TypeParam>,
        ty: TypeExpr,
    },
    Struct(StructDecl),
    SoaTable(SoaTableDecl),
    Enum(EnumDecl),
    Fn(FnDecl),
    QKernel(QKernelDecl),
    Extern(ExternDecl),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Path {
    pub span: Span,
    pub segments: Vec<String>,
}

impl Path {
    pub fn as_joined(&self) -> String {
        self.segments.join("::")
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsePath {
    pub path: Path,
    pub group: Option<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypeParam {
    pub id: NodeId,
    pub span: Span,
    pub kind: TypeParamKind,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TypeParamKind {
    Type {
        mode: Option<Mode>,
        name: String,
        bound: Option<String>,
    },
    Region {
        name: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructDecl {
    pub mode: Option<Mode>,
    pub name: String,
    pub type_params: Vec<TypeParam>,
    pub fields: Vec<FieldDecl>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldDecl {
    pub id: NodeId,
    pub span: Span,
    #[serde(default)]
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub name: String,
    pub ty: TypeExpr,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoaTableDecl {
    pub mode: Option<Mode>,
    pub name: String,
    pub type_params: Vec<TypeParam>,
    pub fields: Vec<SoaFieldDecl>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoaFieldDecl {
    pub id: NodeId,
    pub span: Span,
    pub is_cold: bool,
    pub is_pub: bool,
    pub name: String,
    pub ty: TypeExpr,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnumDecl {
    pub mode: Option<Mode>,
    pub name: String,
    pub type_params: Vec<TypeParam>,
    pub variants: Vec<VariantDecl>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VariantDecl {
    pub id: NodeId,
    pub span: Span,
    pub name: String,
    pub payload: Vec<TypeExpr>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternDecl {
    pub abi: String,
    pub is_braced: bool,
    pub sigs: Vec<FnSig>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FnSig {
    pub id: NodeId,
    pub span: Span,
    pub name: String,
    pub type_params: Vec<TypeParam>,
    pub params: Vec<Param>,
    pub in_region: Option<String>,
    pub ret_type: Option<TypeExpr>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FnDecl {
    pub sig: FnSig,
    pub contracts: Vec<ContractClause>,
    pub body: Block,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QKernelDecl {
    pub id: NodeId,
    pub span: Span,
    pub name: String,
    pub params: Vec<Param>,
    pub ret_type: Option<TypeExpr>,
    pub contracts: Vec<ContractClause>,
    pub body: Block,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Param {
    pub id: NodeId,
    pub span: Span,
    pub is_mut: bool,
    pub name: String,
    pub ty: TypeExpr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContractKind {
    Requires,
    Ensures,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContractClause {
    pub id: NodeId,
    pub span: Span,
    pub kind: ContractKind,
    pub expr: Expr,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TypeExpr {
    pub id: NodeId,
    pub span: Span,
    pub mode: Option<Mode>,
    pub base: BaseType,
    pub region: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BaseType {
    Named {
        path: Path,
        type_args: Vec<TypeExpr>,
    },
    QBit,
    QReg {
        dim: ConstDim,
    },
    Tensor {
        elem: Box<TypeExpr>,
        dims: Vec<Expr>,
    },
    Mps {
        elem: Box<TypeExpr>,
        length: Box<Expr>,
        chi: Box<Expr>,
    },
    Ref {
        is_mut: bool,
        inner: Box<RefInner>,
    },
    Ptr {
        is_mut: bool,
        inner: Box<TypeExpr>,
    },
    Array {
        elem: Box<TypeExpr>,
        len: Box<Expr>,
    },
    Unit,
    Tuple(Vec<TypeExpr>),
    Fn {
        region: Option<String>,
        params: Vec<TypeExpr>,
        ret: Option<Box<TypeExpr>>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RefInner {
    Slice {
        elem: Box<TypeExpr>,
        len: Option<Box<Expr>>,
    },
    Type(Box<TypeExpr>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ConstDim {
    Int {
        value: u64,
        suffix: Option<String>,
        raw: String,
        span: Span,
    },
    Ident {
        name: String,
        span: Span,
    },
    Expr(Box<Expr>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CastType {
    Path(Path),
    Ptr {
        is_mut: bool,
        inner: Box<CastType>,
    },
    Paren(Box<TypeExpr>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Block {
    pub id: NodeId,
    pub span: Span,
    pub stmts: Vec<Stmt>,
    pub tail: Option<Box<TailStmt>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Stmt {
    Tail(TailStmt),
    ParBlock {
        id: NodeId,
        span: Span,
        attrs: Vec<Attr>,
        body: Block,
    },
    ParFor {
        id: NodeId,
        span: Span,
        attrs: Vec<Attr>,
        var_id: NodeId,
        var: String,
        var_span: Span,
        iter: Expr,
        body: Block,
    },
    For {
        id: NodeId,
        span: Span,
        attrs: Vec<Attr>,
        var_id: NodeId,
        var: String,
        var_span: Span,
        iter: Expr,
        body: Block,
    },
    While {
        id: NodeId,
        span: Span,
        cond: Expr,
        body: Block,
    },
    Unsafe {
        id: NodeId,
        span: Span,
        body: Block,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TailStmt {
    Let {
        id: NodeId,
        span: Span,
        attrs: Vec<Attr>,
        is_mut: bool,
        pattern: Pattern,
        ty: Option<TypeExpr>,
        init: Expr,
    },
    Assign {
        id: NodeId,
        span: Span,
        lhs: Expr,
        op: AssignOp,
        rhs: Expr,
    },
    Return {
        id: NodeId,
        span: Span,
        value: Option<Expr>,
    },
    Break {
        id: NodeId,
        span: Span,
        value: Option<Expr>,
    },
    Continue {
        id: NodeId,
        span: Span,
    },
    Invariant {
        id: NodeId,
        span: Span,
        cond: Expr,
    },
    Assert {
        id: NodeId,
        span: Span,
        cond: Expr,
    },
    Expr(Expr),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AssignOp {
    Assign,
    AddAssign,
    SubAssign,
    MulAssign,
    DivAssign,
}

impl AssignOp {
    pub fn as_str(self) -> &'static str {
        match self {
            AssignOp::Assign => "=",
            AssignOp::AddAssign => "+=",
            AssignOp::SubAssign => "-=",
            AssignOp::MulAssign => "*=",
            AssignOp::DivAssign => "/=",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "=" => Some(AssignOp::Assign),
            "+=" => Some(AssignOp::AddAssign),
            "-=" => Some(AssignOp::SubAssign),
            "*=" => Some(AssignOp::MulAssign),
            "/=" => Some(AssignOp::DivAssign),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pattern {
    pub id: NodeId,
    pub span: Span,
    pub kind: PatternKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PatternKind {
    Path(Path),
    VariantTuple {
        path: Path,
        patterns: Vec<Pattern>,
    },
    Tuple(Vec<Pattern>),
    Wildcard,
    Int {
        value: u64,
        suffix: Option<String>,
        raw: String,
    },
    Char(char),
    Bool(bool),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Expr {
    pub id: NodeId,
    pub span: Span,
    pub kind: ExprKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExprKind {
    Literal(Literal),
    Path(Path),
    Unit,
    Tuple(Vec<Expr>),
    Array(Vec<Expr>),
    Block(Block),
    Region {
        name: String,
        name_span: Span,
        body: Block,
    },
    Alloc {
        ty: TypeExpr,
        size: Box<Expr>,
        in_region: Option<String>,
    },
    QRegNew {
        dim: ConstDim,
    },
    TensorNew {
        elem_ty: TypeExpr,
        dims: Vec<Expr>,
        args: Vec<Arg>,
    },
    MpsNew {
        elem_ty: TypeExpr,
        length: Box<Expr>,
        chi: Box<Expr>,
        args: Vec<Arg>,
    },
    TensorContract {
        terms: Vec<ContractTerm>,
        out_indices: Vec<String>,
    },
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Range {
        inclusive: bool,
        start: Box<Expr>,
        end: Box<Expr>,
    },
    Cast {
        expr: Box<Expr>,
        ty: CastType,
    },
    FieldAccess {
        target: Box<Expr>,
        field: String,
    },
    Index {
        target: Box<Expr>,
        indices: Vec<Expr>,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<Arg>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        in_region: Option<String>,
    },
    If {
        cond: Box<Expr>,
        then_block: Block,
        else_branch: Option<ElseBranch>,
    },
    Match {
        scrutinee: Box<Expr>,
        arms: Vec<MatchArm>,
    },
    ParReduce {
        op: ReduceOp,
        init: Box<Expr>,
        var_id: NodeId,
        var: String,
        var_span: Span,
        iter: Box<Expr>,
        body: Block,
    },
    Closure {
        zero_arg_or_or: bool,
        params: Vec<ClosureParam>,
        body: Box<Expr>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ElseBranch {
    Block(Block),
    If(Box<Expr>),
}

impl Drop for ElseBranch {
    fn drop(&mut self) {
        if let ElseBranch::If(boxed) = self {
            let mut next = match &mut boxed.kind {
                ExprKind::If { else_branch, .. } => else_branch.take(),
                _ => None,
            };
            while let Some(mut eb) = next {
                next = if let ElseBranch::If(ref mut inner) = eb {
                    match &mut inner.kind {
                        ExprKind::If { else_branch, .. } => else_branch.take(),
                        _ => None,
                    }
                } else {
                    None
                };
                drop(eb);
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClosureParam {
    pub id: NodeId,
    pub name: String,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchArm {
    pub id: NodeId,
    pub span: Span,
    pub pattern: Pattern,
    pub body: Expr,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Arg {
    pub id: NodeId,
    pub span: Span,
    pub name: Option<String>,
    pub value: Expr,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractTerm {
    pub id: NodeId,
    pub span: Span,
    pub tensor: String,
    pub indices: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Literal {
    Int {
        value: u64,
        suffix: Option<String>,
        raw: String,
    },
    Float {
        value: f64,
        suffix: Option<String>,
        raw: String,
    },
    Str(String),
    Char(char),
    Bool(bool),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnaryOp {
    Not,
    Neg,
    Deref,
    Ref,
    RefMut,
}

impl UnaryOp {
    pub fn as_str(self) -> &'static str {
        match self {
            UnaryOp::Not => "!",
            UnaryOp::Neg => "-",
            UnaryOp::Deref => "*",
            UnaryOp::Ref => "&",
            UnaryOp::RefMut => "&mut",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "!" => Some(UnaryOp::Not),
            "-" => Some(UnaryOp::Neg),
            "*" => Some(UnaryOp::Deref),
            "&" => Some(UnaryOp::Ref),
            "&mut" => Some(UnaryOp::RefMut),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BinOp {
    OrOr,
    AndAnd,
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    BitOr,
    BitXor,
    BitAnd,
    Shl,
    Shr,
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    MatMul,
}

impl BinOp {
    pub fn as_str(self) -> &'static str {
        match self {
            BinOp::OrOr => "||",
            BinOp::AndAnd => "&&",
            BinOp::Eq => "==",
            BinOp::Neq => "!=",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::BitOr => "|",
            BinOp::BitXor => "^",
            BinOp::BitAnd => "&",
            BinOp::Shl => "<<",
            BinOp::Shr => ">>",
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::Rem => "%",
            BinOp::MatMul => "@",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "||" => Some(BinOp::OrOr),
            "&&" => Some(BinOp::AndAnd),
            "==" => Some(BinOp::Eq),
            "!=" => Some(BinOp::Neq),
            "<" => Some(BinOp::Lt),
            "<=" => Some(BinOp::Le),
            ">" => Some(BinOp::Gt),
            ">=" => Some(BinOp::Ge),
            "|" => Some(BinOp::BitOr),
            "^" => Some(BinOp::BitXor),
            "&" => Some(BinOp::BitAnd),
            "<<" => Some(BinOp::Shl),
            ">>" => Some(BinOp::Shr),
            "+" => Some(BinOp::Add),
            "-" => Some(BinOp::Sub),
            "*" => Some(BinOp::Mul),
            "/" => Some(BinOp::Div),
            "%" => Some(BinOp::Rem),
            "@" => Some(BinOp::MatMul),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReduceOp {
    Add,
    Mul,
    BitAnd,
    BitOr,
    BitXor,
    Ident(String),
}

impl ReduceOp {
    pub fn as_str(&self) -> &str {
        match self {
            ReduceOp::Add => "+",
            ReduceOp::Mul => "*",
            ReduceOp::BitAnd => "&",
            ReduceOp::BitOr => "|",
            ReduceOp::BitXor => "^",
            ReduceOp::Ident(s) => s.as_str(),
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s {
            "+" => ReduceOp::Add,
            "*" => ReduceOp::Mul,
            "&" => ReduceOp::BitAnd,
            "|" => ReduceOp::BitOr,
            "^" => ReduceOp::BitXor,
            other => ReduceOp::Ident(other.to_string()),
        }
    }
}

/// Assigns deterministic canonical pre-order `NodeId`s across the entire AST.
pub fn renumber_preorder(prog: &mut Program) {
    struct Counter(u32);
    impl Counter {
        fn next(&mut self) -> NodeId {
            let id = NodeId(self.0);
            self.0 += 1;
            id
        }
    }

    fn visit_attr(c: &mut Counter, attr: &mut Attr) {
        attr.id = c.next();
        for arg in &mut attr.args {
            visit_arg(c, arg);
        }
    }

    fn visit_arg(c: &mut Counter, arg: &mut Arg) {
        arg.id = c.next();
        visit_expr(c, &mut arg.value);
    }

    fn visit_type_param(c: &mut Counter, tp: &mut TypeParam) {
        tp.id = c.next();
    }

    fn visit_type_expr(c: &mut Counter, ty: &mut TypeExpr) {
        ty.id = c.next();
        visit_base_type(c, &mut ty.base);
    }

    fn visit_base_type(c: &mut Counter, base: &mut BaseType) {
        match base {
            BaseType::Named { type_args, .. } => {
                for t in type_args {
                    visit_type_expr(c, t);
                }
            }
            BaseType::QBit => {}
            BaseType::QReg { dim } => visit_const_dim(c, dim),
            BaseType::Tensor { elem, dims } => {
                visit_type_expr(c, elem);
                for d in dims {
                    visit_expr(c, d);
                }
            }
            BaseType::Mps { elem, length, chi } => {
                visit_type_expr(c, elem);
                visit_expr(c, length);
                visit_expr(c, chi);
            }
            BaseType::Ref { inner, .. } => match inner.as_mut() {
                RefInner::Slice { elem, len } => {
                    visit_type_expr(c, elem);
                    if let Some(l) = len {
                        visit_expr(c, l);
                    }
                }
                RefInner::Type(t) => visit_type_expr(c, t),
            },
            BaseType::Ptr { inner, .. } => visit_type_expr(c, inner),
            BaseType::Array { elem, len } => {
                visit_type_expr(c, elem);
                visit_expr(c, len);
            }
            BaseType::Unit => {}
            BaseType::Tuple(ts) => {
                for t in ts {
                    visit_type_expr(c, t);
                }
            }
            BaseType::Fn { params, ret, .. } => {
                for p in params {
                    visit_type_expr(c, p);
                }
                if let Some(r) = ret {
                    visit_type_expr(c, r);
                }
            }
        }
    }

    fn visit_const_dim(c: &mut Counter, dim: &mut ConstDim) {
        if let ConstDim::Expr(e) = dim {
            visit_expr(c, e);
        }
    }

    fn visit_cast_type(c: &mut Counter, ct: &mut CastType) {
        match ct {
            CastType::Path(_) => {}
            CastType::Ptr { inner, .. } => visit_cast_type(c, inner),
            CastType::Paren(t) => visit_type_expr(c, t),
        }
    }

    fn visit_param(c: &mut Counter, p: &mut Param) {
        p.id = c.next();
        visit_type_expr(c, &mut p.ty);
    }

    fn visit_fn_sig(c: &mut Counter, sig: &mut FnSig) {
        sig.id = c.next();
        for tp in &mut sig.type_params {
            visit_type_param(c, tp);
        }
        for p in &mut sig.params {
            visit_param(c, p);
        }
        if let Some(r) = &mut sig.ret_type {
            visit_type_expr(c, r);
        }
    }

    fn visit_pattern(c: &mut Counter, pat: &mut Pattern) {
        pat.id = c.next();
        match &mut pat.kind {
            PatternKind::VariantTuple { patterns, .. } | PatternKind::Tuple(patterns) => {
                for p in patterns {
                    visit_pattern(c, p);
                }
            }
            _ => {}
        }
    }

    fn visit_block(c: &mut Counter, blk: &mut Block) {
        blk.id = c.next();
        for stmt in &mut blk.stmts {
            visit_stmt(c, stmt);
        }
        if let Some(tail) = &mut blk.tail {
            visit_tail_stmt(c, tail);
        }
    }

    fn visit_stmt(c: &mut Counter, stmt: &mut Stmt) {
        match stmt {
            Stmt::Tail(ts) => visit_tail_stmt(c, ts),
            Stmt::ParBlock { id, attrs, body, .. } => {
                *id = c.next();
                for a in attrs {
                    visit_attr(c, a);
                }
                visit_block(c, body);
            }
            Stmt::ParFor {
                id,
                attrs,
                var_id,
                iter,
                body,
                ..
            }
            | Stmt::For {
                id,
                attrs,
                var_id,
                iter,
                body,
                ..
            } => {
                *id = c.next();
                for a in attrs {
                    visit_attr(c, a);
                }
                *var_id = c.next();
                visit_expr(c, iter);
                visit_block(c, body);
            }
            Stmt::While { id, cond, body, .. } => {
                *id = c.next();
                visit_expr(c, cond);
                visit_block(c, body);
            }
            Stmt::Unsafe { id, body, .. } => {
                *id = c.next();
                visit_block(c, body);
            }
        }
    }

    fn visit_tail_stmt(c: &mut Counter, ts: &mut TailStmt) {
        match ts {
            TailStmt::Let {
                id,
                attrs,
                pattern,
                ty,
                init,
                ..
            } => {
                *id = c.next();
                for a in attrs {
                    visit_attr(c, a);
                }
                visit_pattern(c, pattern);
                if let Some(t) = ty {
                    visit_type_expr(c, t);
                }
                visit_expr(c, init);
            }
            TailStmt::Assign { id, lhs, rhs, .. } => {
                *id = c.next();
                visit_expr(c, lhs);
                visit_expr(c, rhs);
            }
            TailStmt::Return { id, value, .. } | TailStmt::Break { id, value, .. } => {
                *id = c.next();
                if let Some(v) = value {
                    visit_expr(c, v);
                }
            }
            TailStmt::Continue { id, .. } => {
                *id = c.next();
            }
            TailStmt::Invariant { id, cond, .. } | TailStmt::Assert { id, cond, .. } => {
                *id = c.next();
                visit_expr(c, cond);
            }
            TailStmt::Expr(e) => visit_expr(c, e),
        }
    }

    fn visit_expr(c: &mut Counter, expr: &mut Expr) {
        if let ExprKind::Block(blk) = &mut expr.kind {
            visit_block(c, blk);
            expr.id = blk.id;
            return;
        }
        expr.id = c.next();
        match &mut expr.kind {
            ExprKind::Literal(_) | ExprKind::Path(_) | ExprKind::Unit => {}
            ExprKind::Tuple(es) | ExprKind::Array(es) => {
                for e in es {
                    visit_expr(c, e);
                }
            }
            ExprKind::Block(_) => unreachable!(),
            ExprKind::Region { body, .. } => visit_block(c, body),
            ExprKind::Alloc { ty, size, .. } => {
                visit_type_expr(c, ty);
                visit_expr(c, size);
            }
            ExprKind::QRegNew { dim } => visit_const_dim(c, dim),
            ExprKind::TensorNew { elem_ty, dims, args } => {
                visit_type_expr(c, elem_ty);
                for d in dims {
                    visit_expr(c, d);
                }
                for a in args {
                    visit_arg(c, a);
                }
            }
            ExprKind::MpsNew {
                elem_ty,
                length,
                chi,
                args,
            } => {
                visit_type_expr(c, elem_ty);
                visit_expr(c, length);
                visit_expr(c, chi);
                for a in args {
                    visit_arg(c, a);
                }
            }
            ExprKind::TensorContract { terms, .. } => {
                for t in terms {
                    t.id = c.next();
                }
            }
            ExprKind::Unary { expr: inner, .. } => visit_expr(c, inner),
            ExprKind::Binary { lhs, rhs, .. } | ExprKind::Range { start: lhs, end: rhs, .. } => {
                visit_expr(c, lhs);
                visit_expr(c, rhs);
            }
            ExprKind::Cast { expr: inner, ty } => {
                visit_expr(c, inner);
                visit_cast_type(c, ty);
            }
            ExprKind::FieldAccess { target, .. } => visit_expr(c, target),
            ExprKind::Index { target, indices } => {
                visit_expr(c, target);
                for idx in indices {
                    visit_expr(c, idx);
                }
            }
            ExprKind::Call { callee, args, .. } => {
                visit_expr(c, callee);
                for a in args {
                    visit_arg(c, a);
                }
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                visit_expr(c, cond);
                visit_block(c, then_block);
                let mut next = else_branch.as_mut();
                while let Some(eb) = next {
                    match eb {
                        ElseBranch::Block(b) => {
                            visit_block(c, b);
                            break;
                        }
                        ElseBranch::If(e) => {
                            if matches!(e.kind, ExprKind::If { .. }) {
                                e.id = c.next();
                                if let ExprKind::If {
                                    cond,
                                    then_block,
                                    else_branch,
                                } = &mut e.kind
                                {
                                    visit_expr(c, cond);
                                    visit_block(c, then_block);
                                    next = else_branch.as_mut();
                                } else {
                                    unreachable!()
                                }
                            } else {
                                visit_expr(c, e);
                                break;
                            }
                        }
                    }
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                visit_expr(c, scrutinee);
                for arm in arms {
                    arm.id = c.next();
                    visit_pattern(c, &mut arm.pattern);
                    visit_expr(c, &mut arm.body);
                }
            }
            ExprKind::ParReduce {
                init,
                var_id,
                iter,
                body,
                ..
            } => {
                visit_expr(c, init);
                *var_id = c.next();
                visit_expr(c, iter);
                visit_block(c, body);
            }
            ExprKind::Closure { params, body, .. } => {
                for p in params {
                    p.id = c.next();
                }
                visit_expr(c, body);
            }
        }
    }

    let mut c = Counter(0);
    prog.id = c.next();
    for item in &mut prog.items {
        item.id = c.next();
        for a in &mut item.attrs {
            visit_attr(&mut c, a);
        }
        match &mut item.body {
            ItemBody::Mod { .. } | ItemBody::Use(_) => {}
            ItemBody::Const { ty, value, .. } => {
                visit_type_expr(&mut c, ty);
                visit_expr(&mut c, value);
            }
            ItemBody::TypeAlias {
                type_params, ty, ..
            } => {
                for tp in type_params {
                    visit_type_param(&mut c, tp);
                }
                visit_type_expr(&mut c, ty);
            }
            ItemBody::Struct(s) => {
                for tp in &mut s.type_params {
                    visit_type_param(&mut c, tp);
                }
                for f in &mut s.fields {
                    f.id = c.next();
                    for a in &mut f.attrs {
                        visit_attr(&mut c, a);
                    }
                    visit_type_expr(&mut c, &mut f.ty);
                }
            }
            ItemBody::SoaTable(s) => {
                for tp in &mut s.type_params {
                    visit_type_param(&mut c, tp);
                }
                for f in &mut s.fields {
                    f.id = c.next();
                    visit_type_expr(&mut c, &mut f.ty);
                }
            }
            ItemBody::Enum(e) => {
                for tp in &mut e.type_params {
                    visit_type_param(&mut c, tp);
                }
                for v in &mut e.variants {
                    v.id = c.next();
                    for p in &mut v.payload {
                        visit_type_expr(&mut c, p);
                    }
                }
            }
            ItemBody::Fn(f) => {
                for tp in &mut f.sig.type_params {
                    visit_type_param(&mut c, tp);
                }
                for p in &mut f.sig.params {
                    visit_param(&mut c, p);
                }
                if let Some(r) = &mut f.sig.ret_type {
                    visit_type_expr(&mut c, r);
                }
                f.sig.id = item.id;
                for cl in &mut f.contracts {
                    cl.id = c.next();
                    visit_expr(&mut c, &mut cl.expr);
                }
                visit_block(&mut c, &mut f.body);
            }
            ItemBody::QKernel(qk) => {
                qk.id = item.id;
                for p in &mut qk.params {
                    visit_param(&mut c, p);
                }
                if let Some(r) = &mut qk.ret_type {
                    visit_type_expr(&mut c, r);
                }
                for cl in &mut qk.contracts {
                    cl.id = c.next();
                    visit_expr(&mut c, &mut cl.expr);
                }
                visit_block(&mut c, &mut qk.body);
            }
            ItemBody::Extern(ext) => {
                for sig in &mut ext.sigs {
                    visit_fn_sig(&mut c, sig);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_op_roundtrips_and_path() {
        for op in [
            AssignOp::Assign,
            AssignOp::AddAssign,
            AssignOp::SubAssign,
            AssignOp::MulAssign,
            AssignOp::DivAssign,
        ] {
            assert_eq!(AssignOp::from_str(op.as_str()), Some(op));
        }
        for op in [
            UnaryOp::Not,
            UnaryOp::Neg,
            UnaryOp::Deref,
            UnaryOp::Ref,
            UnaryOp::RefMut,
        ] {
            assert_eq!(UnaryOp::from_str(op.as_str()), Some(op));
        }
        for op in [
            BinOp::OrOr,
            BinOp::AndAnd,
            BinOp::Eq,
            BinOp::Neq,
            BinOp::Lt,
            BinOp::Le,
            BinOp::Gt,
            BinOp::Ge,
            BinOp::BitOr,
            BinOp::BitXor,
            BinOp::BitAnd,
            BinOp::Shl,
            BinOp::Shr,
            BinOp::Add,
            BinOp::Sub,
            BinOp::Mul,
            BinOp::Div,
            BinOp::Rem,
            BinOp::MatMul,
        ] {
            assert_eq!(BinOp::from_str(op.as_str()), Some(op));
        }
        let p = Path {
            span: Span::default(),
            segments: vec!["std".into(), "io".into()],
        };
        assert_eq!(p.as_joined(), "std::io");
    }

    #[test]
    fn test_renumber_preorder() {
        let sp = Span::default();
        let mut prog = Program {
            id: NodeId(99),
            span: sp,
            items: vec![Item {
                id: NodeId(99),
                span: sp,
                attrs: vec![],
                is_pub: true,
                body: ItemBody::Mod { name: "m".into() },
            }],
        };
        renumber_preorder(&mut prog);
        assert_eq!(prog.id, NodeId(0));
        assert_eq!(prog.items[0].id, NodeId(1));
    }
}
