use std::collections::{BTreeSet, HashMap, HashSet};

use phase_ast::*;
use phase_lexer::Span;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub type RegionId = u32;

/// Authoritative set of valid `#attr` names accepted by HIR (`validate_attr`).
/// Kept in exact set equality with `phase-cli`'s `agent_spec` attributes.
pub const VALID_HIR_ATTRIBUTES: &[&str] = &[
    "simd",
    "gpu",
    "inline",
    "tile",
    "unroll",
    "fuse",
    "schedule",
    "assume_contracts",
    "fast_math",
    "mps",
    "statevector",
    "exact",
    "clifford",
    "soa",
    "repr",
    "packed",
    "offset",
    "orig_addr",
    "orig_sym",
    "test",
    "pure",
];

pub mod linearity {
    pub const IS_LINEAR: u8 = 0x01;
    pub const IS_AFFINE: u8 = 0x02;
    pub const IS_COPY: u8 = 0x04;
    pub const CONSUMED_ON_EXIT: u8 = 0x08;
    pub const BORROW_SHARED: u8 = 0x10;
    pub const BORROW_MUT: u8 = 0x20;
    pub const EXPLICIT_DUP: u8 = 0x40;
}

pub mod effect {
    pub const PURE: u16 = 0x0001;
    pub const MEM_READ: u16 = 0x0002;
    pub const MEM_WRITE: u16 = 0x0004;
    pub const REGION_ALLOC: u16 = 0x0008;
    pub const PARALLEL_FORK: u16 = 0x0010;
    pub const QUANTUM_UNITARY: u16 = 0x0020;
    pub const QUANTUM_MEASURE: u16 = 0x0040;
    pub const FFI_CALL: u16 = 0x0080;
    pub const UNSAFE_OP: u16 = 0x0100;
    pub const TENSOR_AD: u16 = 0x0200;
}

#[derive(Debug, Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[error("[{code}] {message} at {line}:{col}", line = span.line, col = span.col)]
pub struct TypeDiag {
    pub code: String,
    pub message: String,
    pub span: Span,
    pub node_id: Option<NodeId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirRegion {
    pub id: RegionId,
    pub name: String,
    pub parent: Option<RegionId>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirType {
    Unit,
    Bool,
    Int(u16),
    UInt(u16),
    Float(u16),
    Bit1,
    Trit2,
    Str,
    Char,
    QBit,
    QReg {
        dim: Option<u64>,
        dim_name: Option<String>,
    },
    Tensor {
        elem: Box<HirType>,
        rank: usize,
        region: Option<RegionId>,
    },
    Mps {
        elem: Box<HirType>,
    },
    Ref {
        region: Option<RegionId>,
        inner: Box<HirType>,
    },
    MutRef {
        region: Option<RegionId>,
        inner: Box<HirType>,
    },
    Slice {
        elem: Box<HirType>,
    },
    RefSlice {
        elem: Box<HirType>,
        region: Option<RegionId>,
        table_id: Option<NodeId>,
        col: String,
        is_mut: bool,
    },
    Ptr {
        is_mut: bool,
        inner: Box<HirType>,
    },
    Array {
        elem: Box<HirType>,
        len: Option<u64>,
    },
    Tuple(Vec<HirType>),
    Struct {
        name: String,
        mode: Mode,
        fields: Vec<(String, HirType, bool)>,
    },
    SoaTable {
        name: String,
        mode: Mode,
        fields: Vec<(String, HirType, bool, bool)>, // (name, elem_ty, is_pub, is_cold)
        region: Option<RegionId>,
    },
    Enum {
        name: String,
        mode: Mode,
        variants: Vec<(String, Vec<HirType>)>,
    },
    Fn {
        region: Option<RegionId>,
        mode: Mode,
        params: Vec<HirType>,
        ret: Box<HirType>,
    },
    TypeParam {
        name: String,
        mode: Mode,
        is_dup: bool,
    },
    Named(String),
    Range {
        elem: Box<HirType>,
        inclusive: bool,
    },
    Infer(u32),
    Never,
}

impl HirType {
    pub fn is_quantum(&self) -> bool {
        match self {
            HirType::QBit | HirType::QReg { .. } => true,
            HirType::Array { elem, .. } | HirType::RefSlice { elem, .. } => elem.is_quantum(),
            HirType::Tuple(ts) => ts.iter().any(|t| t.is_quantum()),
            HirType::Struct { fields, .. } => fields.iter().any(|(_, t, _)| t.is_quantum()),
            HirType::SoaTable { fields, .. } => fields.iter().any(|(_, t, _, _)| t.is_quantum()),
            HirType::Enum { variants, .. } => {
                variants.iter().any(|(_, ts)| ts.iter().any(|t| t.is_quantum()))
            }
            _ => false,
        }
    }

    pub fn is_scalar(&self) -> bool {
        matches!(
            self,
            HirType::Unit
                | HirType::Bool
                | HirType::Int(_)
                | HirType::UInt(_)
                | HirType::Float(_)
                | HirType::Bit1
                | HirType::Trit2
                | HirType::Char
                | HirType::Ptr { .. }
        )
    }

    pub fn region_bound(&self) -> Option<RegionId> {
        match self {
            HirType::Ref { region, inner } | HirType::MutRef { region, inner } => {
                (*region).or_else(|| inner.region_bound())
            }
            HirType::RefSlice { region, elem, .. } => (*region).or_else(|| elem.region_bound()),
            HirType::Tensor { region, .. } => *region,
            HirType::Fn { region, .. } => *region,
            HirType::Array { elem, .. } => elem.region_bound(),
            HirType::Tuple(ts) => ts.iter().filter_map(|t| t.region_bound()).max(),
            HirType::Struct { fields, .. } => {
                fields.iter().filter_map(|(_, t, _)| t.region_bound()).max()
            }
            HirType::SoaTable { region, fields, .. } => (*region)
                .into_iter()
                .chain(fields.iter().filter_map(|(_, t, _, _)| t.region_bound()))
                .max(),
            HirType::Enum { variants, .. } => variants
                .iter()
                .flat_map(|(_, ps)| ps.iter())
                .filter_map(|t| t.region_bound())
                .max(),
            _ => None,
        }
    }

    pub fn mode(&self) -> Mode {
        match self {
            HirType::Unit
            | HirType::Bool
            | HirType::Int(_)
            | HirType::UInt(_)
            | HirType::Float(_)
            | HirType::Bit1
            | HirType::Trit2
            | HirType::Str
            | HirType::Char
            | HirType::Ptr { .. }
            | HirType::Ref { .. }
            | HirType::Range { .. }
            | HirType::Infer(_)
            | HirType::Never => Mode::Copy,
            HirType::QBit | HirType::QReg { .. } => Mode::Lin,
            HirType::Tensor { .. } | HirType::Mps { .. } | HirType::MutRef { .. } => Mode::Aff,
            HirType::Slice { elem } => elem.mode(),
            HirType::RefSlice { is_mut, .. } => {
                if *is_mut {
                    Mode::Aff
                } else {
                    Mode::Copy
                }
            }
            HirType::Array { elem, .. } => elem.mode(),
            HirType::Tuple(ts) => ts
                .iter()
                .map(HirType::mode)
                .max_by_key(|m| mode_rank(*m))
                .unwrap_or(Mode::Copy),
            HirType::Struct { mode, .. }
            | HirType::SoaTable { mode, .. }
            | HirType::Enum { mode, .. } => *mode,
            HirType::Fn { mode, .. } => *mode,
            HirType::TypeParam { mode, .. } => *mode,
            HirType::Named(_) => Mode::Aff,
        }
    }

    pub fn satisfies_dup(&self) -> bool {
        match self {
            HirType::Unit
            | HirType::Bool
            | HirType::Int(_)
            | HirType::UInt(_)
            | HirType::Float(_)
            | HirType::Bit1
            | HirType::Trit2
            | HirType::Str
            | HirType::Char
            | HirType::Ptr { .. }
            | HirType::Ref { .. }
            | HirType::Range { .. } => true,
            HirType::QBit | HirType::QReg { .. } | HirType::MutRef { .. } => false,
            HirType::Tensor { elem, .. } => {
                !matches!(elem.as_ref(), HirType::Trit2 | HirType::Bit1) && elem.satisfies_dup()
            }
            HirType::Mps { elem } => elem.satisfies_dup(),
            HirType::Slice { elem } | HirType::Array { elem, .. } => elem.satisfies_dup(),
            HirType::RefSlice { is_mut, .. } => !*is_mut,
            HirType::Tuple(ts) => ts.iter().all(HirType::satisfies_dup),
            HirType::Struct { mode, fields, .. } => {
                *mode != Mode::Lin && fields.iter().all(|(_, t, _)| t.satisfies_dup())
            }
            HirType::SoaTable { mode, fields, .. } => {
                *mode != Mode::Lin && fields.iter().all(|(_, t, _, _)| t.satisfies_dup())
            }
            HirType::Enum { mode, variants, .. } => {
                *mode != Mode::Lin
                    && variants
                        .iter()
                        .all(|(_, ps)| ps.iter().all(HirType::satisfies_dup))
            }
            HirType::TypeParam { mode, is_dup, .. } => *mode == Mode::Copy || *is_dup,
            HirType::Fn { mode, .. } => *mode == Mode::Copy,
            HirType::Named(_) | HirType::Infer(_) | HirType::Never => false,
        }
    }
}

fn mode_rank(m: Mode) -> u8 {
    match m {
        Mode::Copy => 0,
        Mode::Aff => 1,
        Mode::Lin => 2,
    }
}

pub fn mode_sup(a: Mode, b: Mode) -> Mode {
    if mode_rank(a) >= mode_rank(b) {
        a
    } else {
        b
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeExitPlan {
    /// LIFO order of affine bindings (`BindingId` = declaring `NodeId`, name) to drop on exit.
    pub aff_drops: Vec<(NodeId, String, bool)>, // (decl_node_id, name, needs_drop_flag)
    /// LIFO order of exited lexical regions requiring `phase_region_exit`.
    pub exited_regions: Vec<RegionId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DropFlagPlan {
    pub binding_id: NodeId,
    pub name: String,
    pub needs_flag: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClosureCaptureInfo {
    pub captured: Vec<(NodeId, String, Mode)>,
    pub closure_mode: Mode,
    pub region_bound: Option<RegionId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OverlayEdgeKind {
    Data,
    Control,
    Region,
    Borrow,
    LinearConsume,
    TensorContract,
    ContractObligation,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayEdge {
    pub src: NodeId,
    pub dst: NodeId,
    pub kind: OverlayEdgeKind,
    pub slot: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TypedHir {
    pub node_types: HashMap<NodeId, HirType>,
    pub node_modes: HashMap<NodeId, Mode>,
    pub node_regions: HashMap<NodeId, RegionId>,
    pub node_effects: HashMap<NodeId, u16>,
    pub node_linearity: HashMap<NodeId, u8>,
    pub regions: Vec<HirRegion>,
    pub scope_exits: HashMap<NodeId, ScopeExitPlan>,
    pub drop_flags: HashMap<NodeId, Vec<DropFlagPlan>>,
    pub dynamic_qreg_checks: HashMap<NodeId, Vec<(NodeId, NodeId)>>,
    pub dynamic_disjoint_checks: HashMap<NodeId, Vec<(NodeId, NodeId)>>,
    pub closure_captures: HashMap<NodeId, ClosureCaptureInfo>,
    pub overlay_edges: Vec<OverlayEdge>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BindingState {
    Owned,
    Moved,
    MaybeMoved,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BorrowTarget {
    target_id: NodeId,
    is_mut: bool,
    field_path: Vec<String>,
    ancestors: Vec<NodeId>,
}

fn field_paths_overlap(a: &[String], b: &[String]) -> bool {
    if a.is_empty() || b.is_empty() {
        return true;
    }
    a.iter().zip(b.iter()).all(|(x, y)| x == y)
}

fn par_keys_conflict(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    if let Some(rest) = a.strip_prefix(b) {
        if rest.starts_with('.') {
            return true;
        }
    }
    if let Some(rest) = b.strip_prefix(a) {
        if rest.starts_with('.') {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone)]
struct VarBinding {
    decl_id: NodeId,
    name: String,
    ty: HirType,
    mode: Mode,
    is_mut: bool,
    state: BindingState,
    region_id: RegionId,
    val_region: Option<RegionId>,
    needs_drop_flag: bool,
    is_borrow_of: Option<BorrowTarget>,
    active_extra_borrows: Vec<BorrowTarget>,
    elem_borrows: Vec<Vec<BorrowTarget>>,
    field_borrows: HashMap<String, Vec<BorrowTarget>>,
    moved_fields: HashSet<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BindingSnap {
    mode: Mode,
    state: BindingState,
    moved_fields: BTreeSet<String>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct FnSigInfo {
    node_id: NodeId,
    type_params: Vec<(String, Mode, bool)>,
    region_params: Vec<String>,
    params: Vec<(String, HirType, bool)>,
    in_region: Option<String>,
    ret_type: HirType,
    ret_region_from_params: Vec<usize>,
    is_extern: bool,
    is_qkernel: bool,
    is_pure: bool,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct ActiveBorrow {
    borrower_id: NodeId,
    target_id: NodeId,
    target_name: String,
    is_mut: bool,
    field_path: Vec<String>,
    const_index: Option<u64>,
    dyn_index_node: Option<NodeId>,
    span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScopeKind {
    Function,
    Block,
    Region(RegionId),
    Loop,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct ScopeFrame {
    kind: ScopeKind,
    region_id: RegionId,
    bindings: Vec<String>,
}

struct Checker {
    diags: Vec<TypeDiag>,
    node_types: HashMap<NodeId, HirType>,
    node_modes: HashMap<NodeId, Mode>,
    node_regions: HashMap<NodeId, RegionId>,
    node_effects: HashMap<NodeId, u16>,
    node_linearity: HashMap<NodeId, u8>,
    regions: Vec<HirRegion>,
    scope_exits: HashMap<NodeId, ScopeExitPlan>,
    drop_flags: HashMap<NodeId, Vec<DropFlagPlan>>,
    dynamic_qreg_checks: HashMap<NodeId, Vec<(NodeId, NodeId)>>,
    dynamic_disjoint_checks: HashMap<NodeId, Vec<(NodeId, NodeId)>>,
    closure_captures: HashMap<NodeId, ClosureCaptureInfo>,
    closure_captured_borrows: HashMap<NodeId, Vec<BorrowTarget>>,
    expr_borrows: HashMap<NodeId, Vec<BorrowTarget>>,
    expr_elem_borrows: HashMap<NodeId, Vec<Vec<BorrowTarget>>>,
    expr_field_borrows: HashMap<NodeId, HashMap<String, Vec<BorrowTarget>>>,
    overlay_edges: Vec<OverlayEdge>,

    fns: HashMap<String, FnSigInfo>,
    fn_has_impure_ffi: HashSet<String>,
    structs: HashMap<String, (Mode, Vec<(String, HirType, bool)>)>,
    struct_defs: HashMap<String, StructDecl>,
    soa_tables: HashMap<String, (Mode, Vec<(String, HirType, bool, bool)>)>,
    soa_table_defs: HashMap<String, SoaTableDecl>,
    enums: HashMap<String, (Mode, Vec<(String, Vec<HirType>)>)>,
    enum_defs: HashMap<String, EnumDecl>,
    type_aliases: HashMap<String, HirType>,
    consts: HashMap<String, HirType>,
    const_int_vals: HashMap<String, i128>,

    scopes: Vec<ScopeFrame>,
    vars: HashMap<String, Vec<VarBinding>>,
    named_regions: HashMap<String, RegionId>,
    active_region_stack: Vec<RegionId>,
    loop_entry_stack: Vec<HashMap<(String, NodeId), BindingSnap>>,
    current_fn_ret: Option<HirType>,
    in_qkernel: bool,
    next_infer: u32,
    infer_subst: HashMap<u32, HirType>,
    validated_literal_diags: HashSet<(NodeId, u32, u32)>,
    unsuffixed_int_lits: Vec<(NodeId, u64, String, bool, Span)>,
    validated_contextual_int_nodes: HashSet<NodeId>,
}

pub fn check_program(prog: &Program) -> Result<TypedHir, Vec<TypeDiag>> {
    let mut c = Checker::new(prog.span);
    c.collect_items(prog);
    c.check_items(prog);
    if !c.infer_subst.is_empty() {
        let keys: Vec<NodeId> = c.node_types.keys().copied().collect();
        for k in keys {
            if let Some(ty) = c.node_types.get(&k).cloned() {
                let resolved = c.resolve_infer(&ty);
                c.node_types.insert(k, resolved);
            }
        }
    }
    c.validate_default_i64_unsuffixed_literals();
    if c.diags.is_empty() {
        Ok(TypedHir {
            node_types: c.node_types,
            node_modes: c.node_modes,
            node_regions: c.node_regions,
            node_effects: c.node_effects,
            node_linearity: c.node_linearity,
            regions: c.regions,
            scope_exits: c.scope_exits,
            drop_flags: c.drop_flags,
            dynamic_qreg_checks: c.dynamic_qreg_checks,
            dynamic_disjoint_checks: c.dynamic_disjoint_checks,
            closure_captures: c.closure_captures,
            overlay_edges: c.overlay_edges,
        })
    } else {
        Err(c.diags)
    }
}

impl Checker {
    fn new(root_span: Span) -> Self {
        let root_region = HirRegion {
            id: 0,
            name: "__global".to_string(),
            parent: None,
            span: root_span,
        };
        Self {
            diags: Vec::new(),
            node_types: HashMap::new(),
            node_modes: HashMap::new(),
            node_regions: HashMap::new(),
            node_effects: HashMap::new(),
            node_linearity: HashMap::new(),
            regions: vec![root_region],
            scope_exits: HashMap::new(),
            drop_flags: HashMap::new(),
            dynamic_qreg_checks: HashMap::new(),
            dynamic_disjoint_checks: HashMap::new(),
            closure_captures: HashMap::new(),
            closure_captured_borrows: HashMap::new(),
            expr_borrows: HashMap::new(),
            expr_elem_borrows: HashMap::new(),
            expr_field_borrows: HashMap::new(),
            overlay_edges: Vec::new(),
            fns: HashMap::new(),
            fn_has_impure_ffi: HashSet::new(),
            structs: HashMap::new(),
            struct_defs: HashMap::new(),
            soa_tables: HashMap::new(),
            soa_table_defs: HashMap::new(),
            enums: HashMap::new(),
            enum_defs: HashMap::new(),
            type_aliases: HashMap::new(),
            consts: HashMap::new(),
            const_int_vals: HashMap::new(),
            scopes: Vec::new(),
            vars: HashMap::new(),
            named_regions: HashMap::new(),
            active_region_stack: vec![0],
            loop_entry_stack: Vec::new(),
            current_fn_ret: None,
            in_qkernel: false,
            next_infer: 0,
            infer_subst: HashMap::new(),
            validated_literal_diags: HashSet::new(),
            unsuffixed_int_lits: Vec::new(),
            validated_contextual_int_nodes: HashSet::new(),
        }
    }

    fn fresh_infer(&mut self) -> HirType {
        let id = self.next_infer;
        self.next_infer += 1;
        HirType::Infer(id)
    }

    fn resolve_infer(&self, ty: &HirType) -> HirType {
        let mut seen = HashSet::new();
        self.resolve_infer_inner(ty, &mut seen)
    }

    fn resolve_infer_inner(&self, ty: &HirType, seen: &mut HashSet<u32>) -> HirType {
        match ty {
            HirType::Infer(id) => {
                if !seen.insert(*id) {
                    return ty.clone();
                }
                if let Some(sub) = self.infer_subst.get(id) {
                    let res = self.resolve_infer_inner(sub, seen);
                    seen.remove(id);
                    res
                } else {
                    seen.remove(id);
                    ty.clone()
                }
            }
            HirType::Ref { region, inner } => HirType::Ref {
                region: *region,
                inner: Box::new(self.resolve_infer_inner(inner, seen)),
            },
            HirType::MutRef { region, inner } => HirType::MutRef {
                region: *region,
                inner: Box::new(self.resolve_infer_inner(inner, seen)),
            },
            HirType::Ptr { is_mut, inner } => HirType::Ptr {
                is_mut: *is_mut,
                inner: Box::new(self.resolve_infer_inner(inner, seen)),
            },
            HirType::Array { elem, len } => HirType::Array {
                elem: Box::new(self.resolve_infer_inner(elem, seen)),
                len: *len,
            },
            HirType::Slice { elem } => HirType::Slice {
                elem: Box::new(self.resolve_infer_inner(elem, seen)),
            },
            HirType::RefSlice {
                elem,
                region,
                table_id,
                col,
                is_mut,
            } => HirType::RefSlice {
                elem: Box::new(self.resolve_infer_inner(elem, seen)),
                region: *region,
                table_id: *table_id,
                col: col.clone(),
                is_mut: *is_mut,
            },
            HirType::Tensor { elem, rank, region } => HirType::Tensor {
                elem: Box::new(self.resolve_infer_inner(elem, seen)),
                rank: *rank,
                region: *region,
            },
            HirType::Mps { elem } => HirType::Mps {
                elem: Box::new(self.resolve_infer_inner(elem, seen)),
            },
            HirType::Range { elem, inclusive } => HirType::Range {
                elem: Box::new(self.resolve_infer_inner(elem, seen)),
                inclusive: *inclusive,
            },
            HirType::Tuple(ts) => HirType::Tuple(
                ts.iter()
                    .map(|t| self.resolve_infer_inner(t, seen))
                    .collect(),
            ),
            HirType::Fn {
                region,
                mode,
                params,
                ret,
            } => HirType::Fn {
                region: *region,
                mode: *mode,
                params: params
                    .iter()
                    .map(|p| self.resolve_infer_inner(p, seen))
                    .collect(),
                ret: Box::new(self.resolve_infer_inner(ret, seen)),
            },
            HirType::Struct { name, mode, fields } => HirType::Struct {
                name: name.clone(),
                mode: *mode,
                fields: fields
                    .iter()
                    .map(|(n, t, p)| (n.clone(), self.resolve_infer_inner(t, seen), *p))
                    .collect(),
            },
            HirType::SoaTable {
                name,
                mode,
                fields,
                region,
            } => HirType::SoaTable {
                name: name.clone(),
                mode: *mode,
                fields: fields
                    .iter()
                    .map(|(n, t, p, c)| (n.clone(), self.resolve_infer_inner(t, seen), *p, *c))
                    .collect(),
                region: *region,
            },
            HirType::Enum {
                name,
                mode,
                variants,
            } => HirType::Enum {
                name: name.clone(),
                mode: *mode,
                variants: variants
                    .iter()
                    .map(|(v, ps)| {
                        (
                            v.clone(),
                            ps.iter()
                                .map(|p| self.resolve_infer_inner(p, seen))
                                .collect(),
                        )
                    })
                    .collect(),
            },
            other => other.clone(),
        }
    }

    fn contains_infer_id(ty: &HirType, target: u32) -> bool {
        match ty {
            HirType::Infer(id) => *id == target,
            HirType::Ref { inner, .. }
            | HirType::MutRef { inner, .. }
            | HirType::Ptr { inner, .. }
            | HirType::Array { elem: inner, .. }
            | HirType::Slice { elem: inner }
            | HirType::RefSlice { elem: inner, .. }
            | HirType::Tensor { elem: inner, .. }
            | HirType::Mps { elem: inner }
            | HirType::Range { elem: inner, .. } => Self::contains_infer_id(inner, target),
            HirType::Tuple(ts) => ts.iter().any(|t| Self::contains_infer_id(t, target)),
            HirType::Fn { params, ret, .. } => {
                params.iter().any(|p| Self::contains_infer_id(p, target))
                    || Self::contains_infer_id(ret, target)
            }
            HirType::Struct { fields, .. } => {
                fields.iter().any(|(_, t, _)| Self::contains_infer_id(t, target))
            }
            HirType::SoaTable { fields, .. } => {
                fields.iter().any(|(_, t, _, _)| Self::contains_infer_id(t, target))
            }
            HirType::Enum { variants, .. } => variants
                .iter()
                .any(|(_, ps)| ps.iter().any(|p| Self::contains_infer_id(p, target))),
            _ => false,
        }
    }

    fn unify_infer(&mut self, a: &HirType, b: &HirType) {
        let ra = self.resolve_infer(a);
        let rb = self.resolve_infer(b);
        if ra == rb || matches!(ra, HirType::Never) || matches!(rb, HirType::Never) {
            return;
        }
        match (ra, rb) {
            (HirType::Infer(id), other) => {
                if !Self::contains_infer_id(&other, id) {
                    self.infer_subst.insert(id, other);
                }
            }
            (other, HirType::Infer(id)) => {
                if !Self::contains_infer_id(&other, id) {
                    self.infer_subst.insert(id, other);
                }
            }
            (HirType::Ref { inner: ia, .. }, HirType::Ref { inner: ib, .. })
            | (HirType::MutRef { inner: ia, .. }, HirType::MutRef { inner: ib, .. })
            | (HirType::Ptr { inner: ia, .. }, HirType::Ptr { inner: ib, .. })
            | (HirType::Array { elem: ia, .. }, HirType::Array { elem: ib, .. })
            | (HirType::Slice { elem: ia }, HirType::Slice { elem: ib })
            | (HirType::RefSlice { elem: ia, .. }, HirType::RefSlice { elem: ib, .. })
            | (HirType::RefSlice { elem: ia, .. }, HirType::Slice { elem: ib })
            | (HirType::Slice { elem: ia }, HirType::RefSlice { elem: ib, .. })
            | (HirType::Tensor { elem: ia, .. }, HirType::Tensor { elem: ib, .. })
            | (HirType::Mps { elem: ia }, HirType::Mps { elem: ib })
            | (HirType::Range { elem: ia, .. }, HirType::Range { elem: ib, .. }) => {
                self.unify_infer(&ia, &ib);
            }
            (HirType::Tuple(ta), HirType::Tuple(tb)) if ta.len() == tb.len() => {
                for (ea, eb) in ta.iter().zip(tb.iter()) {
                    self.unify_infer(ea, eb);
                }
            }
            (
                HirType::Fn {
                    params: pa,
                    ret: ra,
                    ..
                },
                HirType::Fn {
                    params: pb,
                    ret: rb,
                    ..
                },
            ) if pa.len() == pb.len() => {
                for (ea, eb) in pa.iter().zip(pb.iter()) {
                    self.unify_infer(ea, eb);
                }
                self.unify_infer(&ra, &rb);
            }
            _ => {}
        }
    }


    fn current_region(&self) -> RegionId {
        *self.active_region_stack.last().unwrap_or(&0)
    }

    fn diag(&mut self, code: &str, msg: impl Into<String>, span: Span, node_id: Option<NodeId>) {
        self.diags.push(TypeDiag {
            code: code.to_string(),
            message: msg.into(),
            span,
            node_id,
        });
    }

    fn record_node(&mut self, id: NodeId, ty: HirType, eff: u16) {
        let mode = ty.mode();
        let lin_mask = match mode {
            Mode::Copy => linearity::IS_COPY,
            Mode::Aff => linearity::IS_AFFINE,
            Mode::Lin => linearity::IS_LINEAR,
        };
        let r = self.current_region();
        self.node_types.insert(id, ty);
        self.node_modes.insert(id, mode);
        self.node_regions.insert(id, r);
        self.node_effects.insert(id, eff);
        self.node_linearity
            .entry(id)
            .and_modify(|m| *m |= lin_mask)
            .or_insert(lin_mask);
    }

    fn add_linearity_flag(&mut self, id: NodeId, flag: u8) {
        self.node_linearity
            .entry(id)
            .and_modify(|m| *m |= flag)
            .or_insert(flag);
    }

    fn collect_items(&mut self, prog: &Program) {
        // First pass: register structs, enums, type aliases, consts, and function signatures.
        for item in &prog.items {
            match &item.body {
                ItemBody::TypeAlias { name, ty, .. } => {
                    let hty = self.resolve_type_expr(ty, &HashMap::new(), &HashMap::new());
                    self.type_aliases.insert(name.clone(), hty);
                }
                ItemBody::Struct(s) => {
                    let mut tparams = HashMap::new();
                    for tp in &s.type_params {
                        if let TypeParamKind::Type { mode, name, bound } = &tp.kind {
                            tparams.insert(
                                name.clone(),
                                (mode.unwrap_or(Mode::Aff), bound.as_deref() == Some("Dup")),
                            );
                        }
                    }
                    let mut fields = Vec::new();
                    let mut field_sup = Mode::Copy;
                    for f in &s.fields {
                        let mut seen_offset_attr = false;
                        for a in &f.attrs {
                            self.validate_attr(a);
                            if a.name == "offset" {
                                if seen_offset_attr {
                                    self.diag(
                                        "E_INVALID_ATTR",
                                        format!(
                                            "duplicate `#offset(...)` attribute on field `{}.{}`",
                                            s.name, f.name
                                        ),
                                        a.span,
                                        Some(a.id),
                                    );
                                }
                                seen_offset_attr = true;
                                let val_opt = if a.args.len() == 1 {
                                    if let ExprKind::Literal(Literal::Int { value, .. }) =
                                        &a.args[0].value.kind
                                    {
                                        Some(*value)
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                match val_opt {
                                    None => {
                                        self.diag(
                                            "E_INVALID_ATTR",
                                            format!(
                                                "`#offset(...)` on field `{}.{}` expects a single non-negative integer byte offset",
                                                s.name, f.name
                                            ),
                                            a.span,
                                            Some(a.id),
                                        );
                                    }
                                    Some(v) if v > (i64::MAX as u64) || v > (256u64 * 1024 * 1024) => {
                                        self.diag(
                                            "E_INVALID_ATTR",
                                            format!(
                                                "`#offset({v})` on field `{}.{}` exceeds maximum allowed struct byte offset (256 MiB)",
                                                s.name, f.name
                                            ),
                                            a.span,
                                            Some(a.id),
                                        );
                                    }
                                    Some(_) => {}
                                }
                            }
                        }
                        let fty = self.resolve_type_expr(&f.ty, &tparams, &HashMap::new());
                        field_sup = mode_sup(field_sup, fty.mode());
                        fields.push((f.name.clone(), fty, f.is_pub));
                    }
                    let mode = match s.mode {
                        Some(m) => {
                            if mode_rank(field_sup) > mode_rank(m) {
                                self.diag(
                                    "E_MODE_MISMATCH",
                                    format!(
                                        "struct `{}` declared `{:?}` contains `{:?}` field",
                                        s.name, m, field_sup
                                    ),
                                    item.span,
                                    Some(item.id),
                                );
                            }
                            m
                        }
                        None => field_sup,
                    };
                    self.structs.insert(s.name.clone(), (mode, fields));
                    self.struct_defs.insert(s.name.clone(), s.clone());
                }
                ItemBody::SoaTable(s) => {
                    if !s.type_params.is_empty() {
                        self.diag(
                            "E_UNSUPPORTED_GENERIC_SOA",
                            format!(
                                "generic type parameters on soa table `{}` are not supported",
                                s.name
                            ),
                            item.span,
                            Some(item.id),
                        );
                    }
                    let mut tparams = HashMap::new();
                    for tp in &s.type_params {
                        if let TypeParamKind::Type { mode, name, bound } = &tp.kind {
                            tparams.insert(
                                name.clone(),
                                (mode.unwrap_or(Mode::Aff), bound.as_deref() == Some("Dup")),
                            );
                        }
                    }
                    let mut fields = Vec::new();
                    let mut seen_cols = HashSet::new();
                    let mut field_sup = Mode::Aff;
                    for f in &s.fields {
                        if f.name == "len" {
                            self.diag(
                                "E_RESERVED_FIELD",
                                format!(
                                    "soa table `{}` cannot declare column named `len` (reserved for table length)",
                                    s.name
                                ),
                                f.span,
                                Some(f.id),
                            );
                        }
                        if !seen_cols.insert(f.name.clone()) {
                            self.diag(
                                "E_DUPLICATE_FIELD",
                                format!("duplicate column `{}` in soa table `{}`", f.name, s.name),
                                f.span,
                                Some(f.id),
                            );
                        }
                        let fty = self.resolve_type_expr(&f.ty, &tparams, &HashMap::new());
                        if fty.mode() == Mode::Lin {
                            self.diag(
                                "E_LIN_IN_REGION_ALLOC",
                                format!(
                                    "soa table `{}` column `{}` cannot have linear type",
                                    s.name, f.name
                                ),
                                f.span,
                                Some(f.id),
                            );
                        } else if !self.is_soa_zeroable_pod(&fty, 0) {
                            self.diag(
                                "E_SOA_COLUMN_TYPE",
                                format!(
                                    "soa table `{}` column `{}` must have a zero-initializable Copy/POD type (references, slices, tensors, and drop-requiring resources are forbidden)",
                                    s.name, f.name
                                ),
                                f.span,
                                Some(f.id),
                            );
                        }
                        field_sup = mode_sup(field_sup, fty.mode());
                        fields.push((f.name.clone(), fty, f.is_pub, f.is_cold));
                    }
                    let mode = match s.mode {
                        Some(m) => {
                            if mode_rank(field_sup) > mode_rank(m) {
                                self.diag(
                                    "E_MODE_MISMATCH",
                                    format!(
                                        "soa table `{}` declared `{:?}` cannot have `{:?}` storage/column mode (soa tables are region-allocated and at least `aff`)",
                                        s.name, m, field_sup
                                    ),
                                    item.span,
                                    Some(item.id),
                                );
                            }
                            m
                        }
                        None => field_sup,
                    };
                    self.soa_tables.insert(s.name.clone(), (mode, fields));
                    self.soa_table_defs.insert(s.name.clone(), s.clone());
                }
                ItemBody::Enum(e) => {
                    let mut tparams = HashMap::new();
                    for tp in &e.type_params {
                        if let TypeParamKind::Type { mode, name, bound } = &tp.kind {
                            tparams.insert(
                                name.clone(),
                                (mode.unwrap_or(Mode::Aff), bound.as_deref() == Some("Dup")),
                            );
                        }
                    }
                    let mut variants = Vec::new();
                    let mut var_sup = Mode::Copy;
                    for v in &e.variants {
                        let mut pts = Vec::new();
                        for p in &v.payload {
                            let pt = self.resolve_type_expr(p, &tparams, &HashMap::new());
                            var_sup = mode_sup(var_sup, pt.mode());
                            pts.push(pt);
                        }
                        variants.push((v.name.clone(), pts));
                    }
                    let mode = match e.mode {
                        Some(m) => {
                            if mode_rank(var_sup) > mode_rank(m) {
                                self.diag(
                                    "E_MODE_MISMATCH",
                                    format!(
                                        "enum `{}` declared `{:?}` contains `{:?}` variant",
                                        e.name, m, var_sup
                                    ),
                                    item.span,
                                    Some(item.id),
                                );
                            }
                            m
                        }
                        None => var_sup,
                    };
                    self.enums.insert(e.name.clone(), (mode, variants));
                    self.enum_defs.insert(e.name.clone(), e.clone());
                }
                _ => {}
            }
        }

        let mut fn_body_calls: HashMap<String, HashSet<String>> = HashMap::new();
        for item in &prog.items {
            self.validate_attrs(&item.attrs);
            let has_pure_attr = item.attrs.iter().any(|a| a.name == "pure");
            match &item.body {
                ItemBody::Const { name, ty, value, .. } => {
                    let hty = self.resolve_type_expr(ty, &HashMap::new(), &HashMap::new());
                    self.consts.insert(name.clone(), hty);
                    fn eval_item_const_int(e: &Expr, known: &HashMap<String, i128>) -> Option<i128> {
                        match &e.kind {
                            ExprKind::Literal(Literal::Int { value, .. }) => i128::try_from(*value).ok(),
                            ExprKind::Path(p) if p.segments.len() == 1 => known.get(&p.segments[0]).copied(),
                            ExprKind::Unary { op: UnaryOp::Neg, expr } => {
                                eval_item_const_int(expr, known)?.checked_neg()
                            }
                            ExprKind::Binary { op: BinOp::Add, lhs, rhs } => {
                                eval_item_const_int(lhs, known)?.checked_add(eval_item_const_int(rhs, known)?)
                            }
                            ExprKind::Binary { op: BinOp::Sub, lhs, rhs } => {
                                eval_item_const_int(lhs, known)?.checked_sub(eval_item_const_int(rhs, known)?)
                            }
                            ExprKind::Binary { op: BinOp::Mul, lhs, rhs } => {
                                eval_item_const_int(lhs, known)?.checked_mul(eval_item_const_int(rhs, known)?)
                            }
                            ExprKind::Cast { expr, .. } => eval_item_const_int(expr, known),
                            _ => None,
                        }
                    }
                    if let Some(v) = eval_item_const_int(value, &self.const_int_vals) {
                        self.const_int_vals.insert(name.clone(), v);
                    }
                }
                ItemBody::Fn(f) => {
                    let info = self.build_fn_sig_info(&f.sig, false, false, has_pure_attr);
                    let mut calls = HashSet::new();
                    Self::collect_calls_in_block(&f.body, &mut calls);
                    fn_body_calls.insert(f.sig.name.clone(), calls);
                    self.fns.insert(f.sig.name.clone(), info);
                }
                ItemBody::QKernel(qk) => {
                    let sig = FnSig {
                        id: qk.id,
                        span: qk.span,
                        name: qk.name.clone(),
                        type_params: Vec::new(),
                        params: qk.params.clone(),
                        in_region: None,
                        ret_type: qk.ret_type.clone(),
                    };
                    let info = self.build_fn_sig_info(&sig, false, true, has_pure_attr);
                    let mut calls = HashSet::new();
                    Self::collect_calls_in_block(&qk.body, &mut calls);
                    fn_body_calls.insert(qk.name.clone(), calls);
                    self.fns.insert(qk.name.clone(), info);
                }
                ItemBody::Extern(ext) => {
                    for sig in &ext.sigs {
                        let info = self.build_fn_sig_info(sig, true, false, has_pure_attr);
                        if !has_pure_attr {
                            self.fn_has_impure_ffi.insert(sig.name.clone());
                        }
                        self.fns.insert(sig.name.clone(), info);
                    }
                }
                _ => {}
            }
        }
        // Propagate transitive impure FFI / I/O effects across user functions (unless `#pure`).
        let mut changed = true;
        while changed {
            changed = false;
            for (caller, callees) in &fn_body_calls {
                if self.fn_has_impure_ffi.contains(caller)
                    || self.fns.get(caller).is_some_and(|fi| fi.is_pure)
                {
                    continue;
                }
                if callees.iter().any(|c| {
                    self.fn_has_impure_ffi.contains(c)
                        || matches!(
                            c.as_str(),
                            "print_f64"
                                | "print_i64"
                                | "print_str"
                                | "print_bool"
                                | "eprint_f64"
                                | "eprint_i64"
                                | "eprint_str"
                                | "now_ns"
                                | "write_ppm"
                                | "write_bytes"
                                | "read_bytes"
                                | "write_stdout_bytes"
                                | "cli_arg_count"
                                | "cli_arg_bytes"
                                | "gpu_shader_load"
                                | "gpu_dispatch_rgb"
                                | "gpu_shader_free"
                                | "gpu_gfx_live_allocs"
                        )
                }) {
                    self.fn_has_impure_ffi.insert(caller.clone());
                    changed = true;
                }
            }
        }
        self.validate_struct_offsets(prog);
    }

    fn validate_int_literal(
        &mut self,
        value: u64,
        suffix: Option<&str>,
        raw: &str,
        negated: bool,
        span: Span,
        node_id: NodeId,
    ) -> HirType {
        let (ty, max_allowed, type_name, is_unsigned) = match suffix {
            None => (HirType::Int(64), None, "i64", false),
            Some("i8") => (
                HirType::Int(8),
                Some(if negated { 128u64 } else { i8::MAX as u64 }),
                "i8",
                false,
            ),
            Some("i16") => (
                HirType::Int(16),
                Some(if negated { 32_768u64 } else { i16::MAX as u64 }),
                "i16",
                false,
            ),
            Some("i32") => (
                HirType::Int(32),
                Some(if negated {
                    2_147_483_648u64
                } else {
                    i32::MAX as u64
                }),
                "i32",
                false,
            ),
            Some("i64") => (
                HirType::Int(64),
                Some(if negated {
                    9_223_372_036_854_775_808u64
                } else {
                    i64::MAX as u64
                }),
                "i64",
                false,
            ),
            Some("isize") => (
                HirType::Int(64),
                Some(if negated {
                    9_223_372_036_854_775_808u64
                } else {
                    i64::MAX as u64
                }),
                "isize",
                false,
            ),
            Some("u8") => (HirType::UInt(8), Some(u8::MAX as u64), "u8", true),
            Some("u16") => (HirType::UInt(16), Some(u16::MAX as u64), "u16", true),
            Some("u32") => (HirType::UInt(32), Some(u32::MAX as u64), "u32", true),
            Some("u64") => (HirType::UInt(64), Some(u64::MAX), "u64", true),
            Some("usize") => (HirType::UInt(64), Some(u64::MAX), "usize", true),
            Some(bad) => {
                if self
                    .validated_literal_diags
                    .insert((node_id, span.start, span.end))
                {
                    self.diag(
                        "E_INVALID_LITERAL_SUFFIX",
                        format!("unrecognized integer literal suffix `{bad}` in `{raw}`"),
                        span,
                        Some(node_id),
                    );
                }
                return HirType::Int(64);
            }
        };
        let overflowed = (is_unsigned && negated && value > 0)
            || max_allowed.is_some_and(|max_v| value > max_v);
        if overflowed
            && self
                .validated_literal_diags
                .insert((node_id, span.start, span.end))
        {
            let display_lit = if negated {
                format!("-{raw}")
            } else {
                raw.to_string()
            };
            self.diag(
                "E_INT_LITERAL_OVERFLOW",
                format!("integer literal `{display_lit}` overflows type `{type_name}`"),
                span,
                Some(node_id),
            );
        }
        ty
    }

    fn resolve_type_alias(&self, ty: &HirType) -> HirType {
        let mut cur = self.resolve_infer(ty);
        for _ in 0..16 {
            if let HirType::Named(ref name) = cur {
                if let Some(alias) = self.type_aliases.get(name) {
                    cur = self.resolve_infer(alias);
                    continue;
                }
            }
            break;
        }
        cur
    }

    /// Returns `true` iff `expr` is built purely from unsuffixed integer literals and
    /// arithmetic/bitwise/shift/control-flow combinators whose concrete integer width/signedness
    /// comes from the surrounding context (iterative `O(1)`-stack).
    fn is_pure_unsuffixed_int_expr(root: &Expr) -> bool {
        let mut stack: Vec<&Expr> = vec![root];
        while let Some(e) = stack.pop() {
            match &e.kind {
                ExprKind::Literal(Literal::Int { suffix: None, .. }) => {}
                ExprKind::Unary {
                    op: UnaryOp::Neg | UnaryOp::Not,
                    expr: inner,
                } => stack.push(inner),
                ExprKind::Binary {
                    op:
                        BinOp::Add
                        | BinOp::Sub
                        | BinOp::Mul
                        | BinOp::Div
                        | BinOp::Rem
                        | BinOp::BitAnd
                        | BinOp::BitOr
                        | BinOp::BitXor,
                    lhs,
                    rhs,
                } => {
                    stack.push(lhs);
                    stack.push(rhs);
                }
                ExprKind::Binary {
                    op: BinOp::Shl | BinOp::Shr,
                    lhs,
                    ..
                } => stack.push(lhs),
                ExprKind::Block(blk) | ExprKind::Region { body: blk, .. } => {
                    if let Some(TailStmt::Expr(te)) = blk.tail.as_deref() {
                        stack.push(te);
                    } else {
                        return false;
                    }
                }
                ExprKind::If { .. } => {
                    let mut cur = e;
                    loop {
                        let ExprKind::If {
                            then_block,
                            else_branch,
                            ..
                        } = &cur.kind
                        else {
                            return false;
                        };
                        let Some(TailStmt::Expr(te)) = then_block.tail.as_deref() else {
                            return false;
                        };
                        stack.push(te);
                        match else_branch {
                            Some(ElseBranch::If(next_if)) => cur = next_if,
                            Some(ElseBranch::Block(eb)) => {
                                let Some(TailStmt::Expr(ee)) = eb.tail.as_deref() else {
                                    return false;
                                };
                                stack.push(ee);
                                break;
                            }
                            None => return false,
                        }
                    }
                }
                ExprKind::Match { arms, .. } if !arms.is_empty() => {
                    for arm in arms {
                        stack.push(&arm.body);
                    }
                }
                _ => return false,
            }
        }
        true
    }

    fn is_direct_negated_unsuffixed_int(expr: &Expr) -> bool {
        matches!(
            &expr.kind,
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } if matches!(&inner.kind, ExprKind::Literal(Literal::Int { suffix: None, .. }))
        )
    }

    fn validate_unsuffixed_int_for_type(
        &mut self,
        value: u64,
        raw: &str,
        negated: bool,
        expected: &HirType,
        span: Span,
        node_id: NodeId,
    ) {
        let resolved = self.resolve_type_alias(expected);
        match resolved {
            HirType::Int(64) => {
                self.validated_contextual_int_nodes.insert(node_id);
                let max_allowed: u64 = if negated {
                    9_223_372_036_854_775_808u64
                } else {
                    i64::MAX as u64
                };
                if value > max_allowed {
                    if self
                        .validated_literal_diags
                        .insert((node_id, span.start, span.end))
                    {
                        let display_lit = if negated {
                            format!("-{raw}")
                        } else {
                            raw.to_string()
                        };
                        self.diag(
                            "E_INT_LITERAL_OVERFLOW",
                            format!("integer literal `{display_lit}` overflows type `i64`"),
                            span,
                            Some(node_id),
                        );
                    }
                } else {
                    self.node_types.insert(node_id, resolved);
                }
            }
            HirType::UInt(64) => {
                self.validated_contextual_int_nodes.insert(node_id);
                if negated && value > 0 {
                    if self
                        .validated_literal_diags
                        .insert((node_id, span.start, span.end))
                    {
                        self.diag(
                            "E_INT_LITERAL_OVERFLOW",
                            format!("integer literal `-{raw}` overflows type `u64`"),
                            span,
                            Some(node_id),
                        );
                    }
                } else {
                    self.node_types.insert(node_id, resolved);
                }
            }
            HirType::Int(_) | HirType::UInt(_) => {
                self.validated_contextual_int_nodes.insert(node_id);
                self.node_types.insert(node_id, resolved);
            }
            _ => {}
        }
    }

    /// Final sweep over all unsuffixed integer literals whose contextual type was never
    /// narrowed away from the default `i64` (e.g., standalone expression statements,
    /// `match` scrutinees, `assert(...)`, `if`/`while` conditions, `x as f64`, etc.).
    fn validate_default_i64_unsuffixed_literals(&mut self) {
        let lits = std::mem::take(&mut self.unsuffixed_int_lits);
        for (nid, val, raw, neg, span) in lits {
            if self.validated_contextual_int_nodes.contains(&nid) {
                continue;
            }
            let resolved = self
                .node_types
                .get(&nid)
                .map(|t| self.resolve_type_alias(t));
            if matches!(resolved, Some(HirType::Int(64))) {
                self.validate_unsuffixed_int_for_type(val, &raw, neg, &HirType::Int(64), span, nid);
            }
        }
    }

    /// Iteratively validates unsuffixed integer literals against a known contextual type
    /// so literals `> i64::MAX` (or out of range for any contextual signed/unsigned integer
    /// type) are rejected cleanly with `E_INT_LITERAL_OVERFLOW` instead of silently wrapping,
    /// AND propagates concrete integer types to compound unsuffixed expressions so E-Graph
    /// constant folding uses the exact contextual width/signedness (e.g., `u64` `udiv`/`lshr`).
    /// Uses an explicit worklist (`O(1)` Rust call-stack depth on deep `else if` chains).
    fn check_contextual_int_literals(&mut self, root_expr: &Expr, expected_ty: &HirType) {
        let mut worklist: Vec<(&Expr, HirType)> = vec![(root_expr, expected_ty.clone())];
        while let Some((e, exp)) = worklist.pop() {
            let resolved_exp = self.resolve_type_alias(&exp);
            let is_concrete_int = matches!(resolved_exp, HirType::Int(_) | HirType::UInt(_));
            match &e.kind {
                ExprKind::Literal(Literal::Int {
                    value,
                    suffix: None,
                    raw,
                }) => {
                    self.validate_unsuffixed_int_for_type(
                        *value,
                        raw,
                        false,
                        &resolved_exp,
                        e.span,
                        e.id,
                    );
                }
                ExprKind::Unary {
                    op: UnaryOp::Neg,
                    expr: inner,
                } => {
                    if let ExprKind::Literal(Literal::Int {
                        value,
                        suffix: None,
                        raw,
                    }) = &inner.kind
                    {
                        self.validate_unsuffixed_int_for_type(
                            *value,
                            raw,
                            true,
                            &resolved_exp,
                            e.span,
                            e.id,
                        );
                        if is_concrete_int {
                            self.validated_contextual_int_nodes.insert(inner.id);
                            self.node_types.insert(inner.id, resolved_exp);
                        }
                    } else {
                        if is_concrete_int && Self::is_pure_unsuffixed_int_expr(e) {
                            self.node_types.insert(e.id, resolved_exp.clone());
                        }
                        worklist.push((inner, resolved_exp));
                    }
                }
                ExprKind::Unary {
                    op: UnaryOp::Not,
                    expr: inner,
                } => {
                    if is_concrete_int && Self::is_pure_unsuffixed_int_expr(e) {
                        self.node_types.insert(e.id, resolved_exp.clone());
                    }
                    worklist.push((inner, resolved_exp));
                }
                ExprKind::Block(blk) | ExprKind::Region { body: blk, .. } => {
                    if is_concrete_int && Self::is_pure_unsuffixed_int_expr(e) {
                        self.node_types.insert(e.id, resolved_exp.clone());
                    }
                    if let Some(TailStmt::Expr(tail_e)) = blk.tail.as_deref() {
                        worklist.push((tail_e, resolved_exp));
                    }
                }
                ExprKind::If { .. } => {
                    let mut cur = e;
                    loop {
                        if is_concrete_int && Self::is_pure_unsuffixed_int_expr(cur) {
                            self.node_types.insert(cur.id, resolved_exp.clone());
                        }
                        let ExprKind::If {
                            then_block,
                            else_branch,
                            ..
                        } = &cur.kind
                        else {
                            break;
                        };
                        if let Some(TailStmt::Expr(te)) = then_block.tail.as_deref() {
                            worklist.push((te, resolved_exp.clone()));
                        }
                        match else_branch {
                            Some(ElseBranch::If(next_if)) => {
                                cur = next_if;
                            }
                            Some(ElseBranch::Block(eb)) => {
                                if let Some(TailStmt::Expr(te)) = eb.tail.as_deref() {
                                    worklist.push((te, resolved_exp.clone()));
                                }
                                break;
                            }
                            None => break,
                        }
                    }
                }
                ExprKind::Match { arms, .. } => {
                    if is_concrete_int && Self::is_pure_unsuffixed_int_expr(e) {
                        self.node_types.insert(e.id, resolved_exp.clone());
                    }
                    for arm in arms {
                        worklist.push((&arm.body, resolved_exp.clone()));
                    }
                }
                ExprKind::Tuple(elems) => {
                    if let HirType::Tuple(ts) = resolved_exp {
                        for (elem, ety) in elems.iter().zip(ts.into_iter()) {
                            worklist.push((elem, ety));
                        }
                    }
                }
                ExprKind::Array(elems) => {
                    let elem_ty = match resolved_exp {
                        HirType::Array { elem, .. }
                        | HirType::Slice { elem }
                        | HirType::RefSlice { elem, .. } => Some(*elem),
                        _ => None,
                    };
                    if let Some(et) = elem_ty {
                        for elem in elems {
                            worklist.push((elem, et.clone()));
                        }
                    }
                }
                ExprKind::Closure { body, .. } => {
                    if let HirType::Fn { ret, .. } = resolved_exp {
                        worklist.push((body, *ret));
                    }
                }
                ExprKind::Binary { op, lhs, rhs } => {
                    if matches!(
                        op,
                        BinOp::Add
                            | BinOp::Sub
                            | BinOp::Mul
                            | BinOp::Div
                            | BinOp::Rem
                            | BinOp::BitAnd
                            | BinOp::BitOr
                            | BinOp::BitXor
                    ) {
                        if is_concrete_int && Self::is_pure_unsuffixed_int_expr(e) {
                            self.node_types.insert(e.id, resolved_exp.clone());
                        }
                        worklist.push((rhs, resolved_exp.clone()));
                        worklist.push((lhs, resolved_exp));
                    } else if matches!(op, BinOp::Shl | BinOp::Shr) {
                        if is_concrete_int && Self::is_pure_unsuffixed_int_expr(lhs) {
                            self.node_types.insert(e.id, resolved_exp.clone());
                        }
                        worklist.push((lhs, resolved_exp));
                    }
                }
                _ => {}
            }
        }
    }

    fn validate_float_literal(
        &mut self,
        suffix: Option<&str>,
        raw: &str,
        span: Span,
        node_id: NodeId,
    ) -> HirType {
        match suffix {
            None => HirType::Float(64),
            Some("f16") => HirType::Float(16),
            Some("f32") => HirType::Float(32),
            Some("f64") => HirType::Float(64),
            Some(bad) => {
                if self
                    .validated_literal_diags
                    .insert((node_id, span.start, span.end))
                {
                    self.diag(
                        "E_INVALID_LITERAL_SUFFIX",
                        format!("unrecognized float literal suffix `{bad}` in `{raw}`"),
                        span,
                        Some(node_id),
                    );
                }
                HirType::Float(64)
            }
        }
    }

    fn validate_expr_literals(&mut self, root: &Expr) {
        let mut stack: Vec<&Expr> = vec![root];
        while let Some(e) = stack.pop() {
            match &e.kind {
                ExprKind::Literal(Literal::Int { value, suffix, raw }) => {
                    let _ = self.validate_int_literal(
                        *value,
                        suffix.as_deref(),
                        raw,
                        false,
                        e.span,
                        e.id,
                    );
                }
                ExprKind::Literal(Literal::Float { suffix, raw, .. }) => {
                    let _ = self.validate_float_literal(suffix.as_deref(), raw, e.span, e.id);
                }
                ExprKind::Unary {
                    op: UnaryOp::Neg,
                    expr: inner,
                } => {
                    if let ExprKind::Literal(Literal::Int { value, suffix, raw }) = &inner.kind {
                        let _ = self.validate_int_literal(
                            *value,
                            suffix.as_deref(),
                            raw,
                            true,
                            e.span,
                            e.id,
                        );
                    } else {
                        stack.push(inner);
                    }
                }
                ExprKind::Unary { expr: inner, .. } => stack.push(inner),
                ExprKind::Binary { lhs, rhs, .. } => {
                    stack.push(rhs);
                    stack.push(lhs);
                }
                ExprKind::Range { start, end, .. } => {
                    stack.push(end);
                    stack.push(start);
                }
                ExprKind::Tuple(es) | ExprKind::Array(es) => {
                    for item in es.iter().rev() {
                        stack.push(item);
                    }
                }
                ExprKind::Cast { expr: inner, .. } | ExprKind::FieldAccess { target: inner, .. } => {
                    stack.push(inner);
                }
                ExprKind::Index { target, indices } => {
                    for idx in indices.iter().rev() {
                        stack.push(idx);
                    }
                    stack.push(target);
                }
                ExprKind::Call { callee, args, .. } => {
                    for a in args.iter().rev() {
                        stack.push(&a.value);
                    }
                    stack.push(callee);
                }
                ExprKind::QRegNew {
                    dim: ConstDim::Int { value, suffix, raw, span },
                } => {
                    let _ = self.validate_int_literal(
                        *value,
                        suffix.as_deref(),
                        raw,
                        false,
                        *span,
                        e.id,
                    );
                }
                ExprKind::QRegNew {
                    dim: ConstDim::Expr(de),
                } => stack.push(de),
                ExprKind::TensorNew { dims, args, .. } => {
                    for a in args.iter().rev() {
                        stack.push(&a.value);
                    }
                    for d in dims.iter().rev() {
                        stack.push(d);
                    }
                }
                ExprKind::MpsNew {
                    length, chi, args, ..
                } => {
                    for a in args.iter().rev() {
                        stack.push(&a.value);
                    }
                    stack.push(chi);
                    stack.push(length);
                }
                ExprKind::Alloc { size, .. } => stack.push(size),
                ExprKind::If {
                    cond,
                    then_block,
                    else_branch,
                } => {
                    let mut cur_else = else_branch.as_ref();
                    let mut cur_cond = cond.as_ref();
                    let mut cur_then = then_block;
                    loop {
                        stack.push(cur_cond);
                        for st in &cur_then.stmts {
                            if let Stmt::Tail(TailStmt::Expr(se)) = st {
                                stack.push(se);
                            }
                        }
                        if let Some(t) = &cur_then.tail {
                            if let TailStmt::Expr(te) = t.as_ref() {
                                stack.push(te);
                            }
                        }
                        match cur_else {
                            Some(ElseBranch::If(next_if)) => {
                                if let ExprKind::If {
                                    cond: nc,
                                    then_block: nt,
                                    else_branch: ne,
                                } = &next_if.kind
                                {
                                    cur_cond = nc;
                                    cur_then = nt;
                                    cur_else = ne.as_ref();
                                    continue;
                                }
                                stack.push(next_if);
                                break;
                            }
                            Some(ElseBranch::Block(eb)) => {
                                for st in &eb.stmts {
                                    if let Stmt::Tail(TailStmt::Expr(se)) = st {
                                        stack.push(se);
                                    }
                                }
                                if let Some(t) = &eb.tail {
                                    if let TailStmt::Expr(te) = t.as_ref() {
                                        stack.push(te);
                                    }
                                }
                                break;
                            }
                            None => break,
                        }
                    }
                }
                ExprKind::Block(blk) | ExprKind::Region { body: blk, .. } => {
                    for st in &blk.stmts {
                        if let Stmt::Tail(TailStmt::Expr(se)) = st {
                            stack.push(se);
                        }
                    }
                    if let Some(t) = &blk.tail {
                        if let TailStmt::Expr(te) = t.as_ref() {
                            stack.push(te);
                        }
                    }
                }
                ExprKind::Closure { body, .. } => stack.push(body),
                _ => {}
            }
        }
    }

    fn validate_attr(&mut self, attr: &Attr) {
        let known = VALID_HIR_ATTRIBUTES.contains(&attr.name.as_str());
        if !known {
            self.diag(
                "E_INVALID_ATTR",
                format!("unrecognized attribute `#{}`", attr.name),
                attr.span,
                Some(attr.id),
            );
        }
        for arg in &attr.args {
            self.validate_expr_literals(&arg.value);
        }
    }

    fn validate_attrs(&mut self, attrs: &[Attr]) {
        for a in attrs {
            self.validate_attr(a);
        }
    }

    fn validate_struct_offsets(&mut self, prog: &Program) {
        const MAX_STRUCT_BYTES: u64 = 256u64 * 1024 * 1024;
        for item in &prog.items {
            let ItemBody::Struct(s) = &item.body else {
                continue;
            };
            let is_packed = item.attrs.iter().any(|a| a.name == "packed");
            let Some((_, field_tys)) = self.structs.get(&s.name).cloned() else {
                continue;
            };
            let mut cur_off: u64 = 0;
            let mut max_align: u64 = 1;
            for (idx, f) in s.fields.iter().enumerate() {
                let fty = field_tys
                    .get(idx)
                    .map(|(_, t, _)| t)
                    .cloned()
                    .unwrap_or(HirType::Unit);
                let sz = self.type_size_bytes(&fty) as u64;
                let al = if is_packed {
                    1u64
                } else {
                    (sz.clamp(1, 8)).next_power_of_two().min(8)
                };
                let mut exp_off: Option<(u64, Span, NodeId)> = None;
                for a in &f.attrs {
                    if a.name == "offset" {
                        if let Some(arg) = a.args.first() {
                            if let ExprKind::Literal(Literal::Int { value, .. }) = &arg.value.kind {
                                exp_off = Some((*value, a.span, a.id));
                            }
                        }
                    }
                }
                let target_off = if let Some((exp, aspan, aid)) = exp_off {
                    if exp > (i64::MAX as u64) || exp > MAX_STRUCT_BYTES {
                        continue;
                    }
                    if exp < cur_off {
                        self.diag(
                            "E_INVALID_ATTR",
                            format!(
                                "struct `{}` field `{}` `#offset({exp})` overlaps or precedes previous field ending at byte {cur_off}",
                                s.name, f.name
                            ),
                            aspan,
                            Some(aid),
                        );
                        continue;
                    }
                    exp
                } else if is_packed {
                    cur_off
                } else {
                    let mask = al - 1;
                    match cur_off.checked_add(mask) {
                        Some(v) => v & !mask,
                        None => {
                            self.diag(
                                "E_INVALID_ATTR",
                                format!("struct `{}` field `{}` layout offset overflow", s.name, f.name),
                                f.span,
                                Some(f.id),
                            );
                            break;
                        }
                    }
                };
                if !is_packed {
                    max_align = max_align.max(al);
                }
                match target_off.checked_add(sz) {
                    Some(next_off) if next_off <= MAX_STRUCT_BYTES && next_off <= (i64::MAX as u64) => {
                        cur_off = next_off;
                    }
                    _ => {
                        self.diag(
                            "E_INVALID_ATTR",
                            format!(
                                "struct `{}` field `{}` size overflows maximum struct size (256 MiB)",
                                s.name, f.name
                            ),
                            f.span,
                            Some(f.id),
                        );
                        break;
                    }
                }
            }
            let mask = max_align.saturating_sub(1);
            if let Some(aligned_end) = cur_off.checked_add(mask).map(|v| v & !mask) {
                if aligned_end > MAX_STRUCT_BYTES || aligned_end > (i64::MAX as u64) {
                    self.diag(
                        "E_INVALID_ATTR",
                        format!("struct `{}` total aligned size exceeds 256 MiB", s.name),
                        item.span,
                        Some(item.id),
                    );
                }
            }
        }
    }

    fn collect_calls_in_block(blk: &Block, out: &mut HashSet<String>) {
        for s in &blk.stmts {
            match s {
                Stmt::Tail(ts) => Self::collect_calls_in_tail(ts, out),
                Stmt::ParBlock { body, .. } | Stmt::Unsafe { body, .. } => {
                    Self::collect_calls_in_block(body, out);
                }
                Stmt::ParFor { iter, body, .. } | Stmt::For { iter, body, .. } => {
                    Self::collect_calls_in_expr(iter, out);
                    Self::collect_calls_in_block(body, out);
                }
                Stmt::While { cond, body, .. } => {
                    Self::collect_calls_in_expr(cond, out);
                    Self::collect_calls_in_block(body, out);
                }
            }
        }
        if let Some(tail) = &blk.tail {
            Self::collect_calls_in_tail(tail, out);
        }
    }

    fn collect_calls_in_tail(ts: &TailStmt, out: &mut HashSet<String>) {
        match ts {
            TailStmt::Let { init, .. } => Self::collect_calls_in_expr(init, out),
            TailStmt::Assign { lhs, rhs, .. } => {
                Self::collect_calls_in_expr(lhs, out);
                Self::collect_calls_in_expr(rhs, out);
            }
            TailStmt::Return { value: Some(v), .. } | TailStmt::Break { value: Some(v), .. } => {
                Self::collect_calls_in_expr(v, out);
            }
            TailStmt::Invariant { cond, .. } | TailStmt::Assert { cond, .. } => {
                Self::collect_calls_in_expr(cond, out);
            }
            TailStmt::Expr(e) => Self::collect_calls_in_expr(e, out),
            _ => {}
        }
    }

    fn collect_calls_in_expr(expr: &Expr, out: &mut HashSet<String>) {
        match &expr.kind {
            ExprKind::Call { callee, args, .. } => {
                if let ExprKind::Path(p) = &callee.kind {
                    out.insert(p.as_joined());
                }
                Self::collect_calls_in_expr(callee, out);
                for a in args {
                    Self::collect_calls_in_expr(&a.value, out);
                }
            }
            ExprKind::Tuple(es) | ExprKind::Array(es) => {
                for e in es {
                    Self::collect_calls_in_expr(e, out);
                }
            }
            ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
                Self::collect_calls_in_block(b, out);
            }
            ExprKind::Unary { expr: e, .. }
            | ExprKind::Cast { expr: e, .. }
            | ExprKind::FieldAccess { target: e, .. } => Self::collect_calls_in_expr(e, out),
            ExprKind::Binary { lhs, rhs, .. } | ExprKind::Range { start: lhs, end: rhs, .. } => {
                Self::collect_calls_in_expr(lhs, out);
                Self::collect_calls_in_expr(rhs, out);
            }
            ExprKind::Index { target, indices } => {
                Self::collect_calls_in_expr(target, out);
                for idx in indices {
                    Self::collect_calls_in_expr(idx, out);
                }
            }
            ExprKind::If { .. } => {
                let mut cur = expr;
                while let ExprKind::If {
                    cond,
                    then_block,
                    else_branch,
                } = &cur.kind
                {
                    Self::collect_calls_in_expr(cond, out);
                    Self::collect_calls_in_block(then_block, out);
                    match else_branch {
                        Some(ElseBranch::Block(b)) => {
                            Self::collect_calls_in_block(b, out);
                            break;
                        }
                        Some(ElseBranch::If(e)) => {
                            cur = e;
                        }
                        None => break,
                    }
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                Self::collect_calls_in_expr(scrutinee, out);
                for arm in arms {
                    Self::collect_calls_in_expr(&arm.body, out);
                }
            }
            ExprKind::ParReduce {
                init, iter, body, ..
            } => {
                Self::collect_calls_in_expr(init, out);
                Self::collect_calls_in_expr(iter, out);
                Self::collect_calls_in_block(body, out);
            }
            ExprKind::Closure { body, .. } => Self::collect_calls_in_expr(body, out),
            _ => {}
        }
    }

    fn build_fn_sig_info(
        &mut self,
        sig: &FnSig,
        is_extern: bool,
        is_qkernel: bool,
        is_pure: bool,
    ) -> FnSigInfo {
        let mut tparams = HashMap::new();
        let mut tp_list = Vec::new();
        let mut rparams = HashMap::new();
        let mut rp_list = Vec::new();
        let mut next_r = 10000u32;

        if let Some(in_r) = &sig.in_region {
            rparams.insert(in_r.clone(), next_r);
            rp_list.push(in_r.clone());
            next_r += 1;
        }
        for tp in &sig.type_params {
            match &tp.kind {
                TypeParamKind::Type { mode, name, bound } => {
                    let m = mode.unwrap_or(Mode::Aff);
                    let is_dup = bound.as_deref() == Some("Dup");
                    tparams.insert(name.clone(), (m, is_dup));
                    tp_list.push((name.clone(), m, is_dup));
                }
                TypeParamKind::Region { name } => {
                    rparams.insert(name.clone(), next_r);
                    rp_list.push(name.clone());
                    next_r += 1;
                }
            }
        }
        let mut params = Vec::new();
        for p in &sig.params {
            let pty = self.resolve_type_expr(&p.ty, &tparams, &rparams);
            params.push((p.name.clone(), pty, p.is_mut));
        }
        let ret_type = sig
            .ret_type
            .as_ref()
            .map(|r| self.resolve_type_expr(r, &tparams, &rparams))
            .unwrap_or(HirType::Unit);

        let mut ret_region_from_params = Vec::new();
        let ret_has_region_capable = type_contains_ref_or_region(&ret_type);
        if ret_has_region_capable {
            if let Some(rr) = ret_type.region_bound() {
                for (i, (_, pt, _)) in params.iter().enumerate() {
                    if pt.region_bound() == Some(rr) {
                        ret_region_from_params.push(i);
                    }
                }
            } else {
                for (i, (_, pt, _)) in params.iter().enumerate() {
                    if type_contains_ref_or_region(pt) {
                        ret_region_from_params.push(i);
                    }
                }
            }
        }

        FnSigInfo {
            node_id: sig.id,
            type_params: tp_list,
            region_params: rp_list,
            params,
            in_region: sig.in_region.clone(),
            ret_type,
            ret_region_from_params,
            is_extern,
            is_qkernel,
            is_pure,
        }
    }

    fn resolve_type_expr(
        &mut self,
        ty: &TypeExpr,
        tparams: &HashMap<String, (Mode, bool)>,
        rparams: &HashMap<String, RegionId>,
    ) -> HirType {
        let region_id = ty.region.as_ref().and_then(|r| {
            self.named_regions
                .get(r)
                .copied()
                .or_else(|| rparams.get(r).copied())
        });
        let base = match &ty.base {
            BaseType::Unit => HirType::Unit,
            BaseType::QBit => HirType::QBit,
            BaseType::QReg { dim } => {
                let (d, dn) = match dim {
                    ConstDim::Int {
                        value,
                        suffix,
                        raw,
                        span,
                    } => {
                        let _ = self.validate_int_literal(
                            *value,
                            suffix.as_deref(),
                            raw,
                            false,
                            *span,
                            ty.id,
                        );
                        (Some(*value), None)
                    }
                    ConstDim::Ident { name, .. } => (None, Some(name.clone())),
                    ConstDim::Expr(e) => {
                        self.validate_expr_literals(e);
                        (None, None)
                    }
                };
                HirType::QReg { dim: d, dim_name: dn }
            }
            BaseType::Tensor { elem, dims } => {
                for d in dims {
                    self.validate_expr_literals(d);
                }
                HirType::Tensor {
                    elem: Box::new(self.resolve_type_expr(elem, tparams, rparams)),
                    rank: dims.len(),
                    region: region_id,
                }
            }
            BaseType::Mps { elem, length, chi } => {
                self.validate_expr_literals(length);
                self.validate_expr_literals(chi);
                HirType::Mps {
                    elem: Box::new(self.resolve_type_expr(elem, tparams, rparams)),
                }
            }
            BaseType::Ref { is_mut, inner } => {
                let inner_ty = match inner.as_ref() {
                    RefInner::Slice { elem, len } => {
                        let e = self.resolve_type_expr(elem, tparams, rparams);
                        if let Some(len_expr) = len {
                            self.validate_expr_literals(len_expr);
                            let len_val = match &len_expr.kind {
                                ExprKind::Literal(Literal::Int { value, .. }) => Some(*value),
                                _ => None,
                            };
                            HirType::Array {
                                elem: Box::new(e),
                                len: len_val,
                            }
                        } else {
                            HirType::Slice { elem: Box::new(e) }
                        }
                    }
                    RefInner::Type(t) => self.resolve_type_expr(t, tparams, rparams),
                };
                if *is_mut {
                    HirType::MutRef {
                        region: region_id,
                        inner: Box::new(inner_ty),
                    }
                } else {
                    HirType::Ref {
                        region: region_id,
                        inner: Box::new(inner_ty),
                    }
                }
            }
            BaseType::Ptr { is_mut, inner } => HirType::Ptr {
                is_mut: *is_mut,
                inner: Box::new(self.resolve_type_expr(inner, tparams, rparams)),
            },
            BaseType::Array { elem, len } => {
                self.validate_expr_literals(len);
                let len_val = match &len.kind {
                    ExprKind::Literal(Literal::Int { value, .. }) => Some(*value),
                    _ => None,
                };
                HirType::Array {
                    elem: Box::new(self.resolve_type_expr(elem, tparams, rparams)),
                    len: len_val,
                }
            }
            BaseType::Tuple(ts) => HirType::Tuple(
                ts.iter()
                    .map(|t| self.resolve_type_expr(t, tparams, rparams))
                    .collect(),
            ),
            BaseType::Fn { region, params, ret } => {
                let fn_r = region.as_ref().and_then(|r| {
                    self.named_regions
                        .get(r)
                        .copied()
                        .or_else(|| rparams.get(r).copied())
                });
                let r_eff = fn_r.or(region_id);
                let ps = params
                    .iter()
                    .map(|p| self.resolve_type_expr(p, tparams, rparams))
                    .collect();
                let rt = ret
                    .as_ref()
                    .map(|r| self.resolve_type_expr(r, tparams, rparams))
                    .unwrap_or(HirType::Unit);
                HirType::Fn {
                    region: r_eff,
                    mode: ty.mode.unwrap_or(if r_eff.is_some() { Mode::Aff } else { Mode::Copy }),
                    params: ps,
                    ret: Box::new(rt),
                }
            }
            BaseType::Named { path, type_args } => {
                for ta in type_args {
                    let _ = self.resolve_type_expr(ta, tparams, rparams);
                }
                let name = path.as_joined();
                match name.as_str() {
                    "bool" => HirType::Bool,
                    "char" => HirType::Char,
                    "str" => HirType::Str,
                    "i8" => HirType::Int(8),
                    "i16" => HirType::Int(16),
                    "i32" => HirType::Int(32),
                    "i64" => HirType::Int(64),
                    "isize" => HirType::Int(64),
                    "u8" => HirType::UInt(8),
                    "u16" => HirType::UInt(16),
                    "u32" => HirType::UInt(32),
                    "u64" => HirType::UInt(64),
                    "usize" => HirType::UInt(64),
                    "f16" => HirType::Float(16),
                    "bf16" => HirType::Float(16),
                    "f32" => HirType::Float(32),
                    "f64" => HirType::Float(64),
                    "b1" => HirType::Bit1,
                    "t2" => HirType::Trit2,
                    _ => {
                        if let Some((m, is_dup)) = tparams.get(&name) {
                            HirType::TypeParam {
                                name,
                                mode: *m,
                                is_dup: *is_dup,
                            }
                        } else if let Some((m, fields)) = self.structs.get(&name) {
                            HirType::Struct {
                                name,
                                mode: *m,
                                fields: fields.clone(),
                            }
                        } else if let Some((m, fields)) = self.soa_tables.get(&name) {
                            HirType::SoaTable {
                                name,
                                mode: *m,
                                fields: fields.clone(),
                                region: region_id,
                            }
                        } else if let Some((m, variants)) = self.enums.get(&name) {
                            HirType::Enum {
                                name,
                                mode: *m,
                                variants: variants.clone(),
                            }
                        } else if let Some(alias) = self.type_aliases.get(&name) {
                            alias.clone()
                        } else {
                            HirType::Named(name)
                        }
                    }
                }
            }
        };
        if let Some(m) = ty.mode {
            match base {
                HirType::Struct { name, fields, .. } => HirType::Struct {
                    name,
                    mode: m,
                    fields,
                },
                HirType::SoaTable {
                    name,
                    fields,
                    region,
                    ..
                } => HirType::SoaTable {
                    name,
                    mode: m,
                    fields,
                    region,
                },
                HirType::Enum { name, variants, .. } => HirType::Enum {
                    name,
                    mode: m,
                    variants,
                },
                HirType::TypeParam { name, is_dup, .. } => HirType::TypeParam {
                    name,
                    mode: m,
                    is_dup,
                },
                other => other,
            }
        } else {
            base
        }
    }

    fn check_items(&mut self, prog: &Program) {
        for item in &prog.items {
            match &item.body {
                ItemBody::Const { ty, value, .. } => {
                    let expected = self.resolve_type_expr(ty, &HashMap::new(), &HashMap::new());
                    let (actual, _) = self.check_expr(value);
                    self.check_contextual_int_literals(value, &expected);
                    self.record_node(item.id, expected.clone(), effect::PURE);
                    let _ = self.types_compatible(&expected, &actual);
                }
                ItemBody::Fn(f) => {
                    self.check_fn(item.id, &f.sig, &f.contracts, &f.body, false);
                }
                ItemBody::QKernel(qk) => {
                    let sig = FnSig {
                        id: qk.id,
                        span: qk.span,
                        name: qk.name.clone(),
                        type_params: Vec::new(),
                        params: qk.params.clone(),
                        in_region: None,
                        ret_type: qk.ret_type.clone(),
                    };
                    self.check_fn(item.id, &sig, &qk.contracts, &qk.body, true);
                }
                _ => {
                    self.record_node(item.id, HirType::Unit, effect::PURE);
                }
            }
        }
    }

    fn check_fn(
        &mut self,
        fn_node_id: NodeId,
        sig: &FnSig,
        contracts: &[ContractClause],
        body: &Block,
        is_qkernel: bool,
    ) {
        self.in_qkernel = is_qkernel;
        let info = self.fns.get(&sig.name).cloned().unwrap();

        let fn_region_id = if let Some(in_r) = &sig.in_region {
            let rid = self.regions.len() as RegionId;
            self.regions.push(HirRegion {
                id: rid,
                name: in_r.clone(),
                parent: Some(0),
                span: sig.span,
            });
            self.named_regions.insert(in_r.clone(), rid);
            self.active_region_stack.push(rid);
            rid
        } else {
            0
        };

        // Also register named region params from `<@r>` so `@r` types resolve cleanly.
        let mut pushed_rparams = Vec::new();
        for (i, rp) in info.region_params.iter().enumerate() {
            if sig.in_region.as_deref() != Some(rp.as_str()) {
                let rid = 10000 + i as u32;
                self.named_regions.insert(rp.clone(), rid);
                pushed_rparams.push(rp.clone());
            }
        }

        self.push_scope(ScopeKind::Function, fn_region_id);

        for (p, (_, pty, is_mut)) in sig.params.iter().zip(info.params.iter()) {
            self.record_node(p.id, pty.clone(), effect::PURE);
            self.bind_var(p.id, p.name.clone(), pty.clone(), *is_mut, None, p.span);
        }

        for cl in contracts {
            let (_, eff) = self.check_expr(&cl.expr);
            self.record_node(cl.id, HirType::Bool, eff);
            self.overlay_edges.push(OverlayEdge {
                src: fn_node_id,
                dst: cl.id,
                kind: OverlayEdgeKind::ContractObligation,
                slot: None,
            });
        }

        let prev_fn_ret = self.current_fn_ret.replace(info.ret_type.clone());
        let (ret_ty, body_eff) = self.check_block(body, Some(&info.ret_type));
        self.current_fn_ret = prev_fn_ret;
        self.record_node(fn_node_id, info.ret_type.clone(), body_eff);

        if !matches!(ret_ty, HirType::Never) {
            self.check_types_compatible(&info.ret_type, &ret_ty, body.span, fn_node_id);
            if let Some(TailStmt::Expr(tail_e)) = body.tail.as_deref() {
                self.check_contextual_int_literals(tail_e, &info.ret_type);
            }
        }

        // Check return type region escape (cannot return local region reference from fn)
        if let Some(r_bound) = ret_ty.region_bound() {
            if r_bound < 10000 && sig.in_region.is_none() && r_bound != 0 {
                self.diag(
                    "E_REGION_ESCAPE",
                    "cannot return region-bound reference from function",
                    body.span,
                    Some(body.id),
                );
            }
        }

        // Check unconsumed lin bindings and record exit cleanup
        let exit_plan = self.pop_scope(body.span);
        self.scope_exits.insert(fn_node_id, exit_plan);

        for rp in pushed_rparams {
            self.named_regions.remove(&rp);
        }
        if let Some(in_r) = &sig.in_region {
            self.named_regions.remove(in_r);
            self.active_region_stack.pop();
        }
        self.in_qkernel = false;
    }

    fn push_scope(&mut self, kind: ScopeKind, region_id: RegionId) {
        self.scopes.push(ScopeFrame {
            kind,
            region_id,
            bindings: Vec::new(),
        });
    }

    fn bind_var(
        &mut self,
        decl_id: NodeId,
        name: String,
        ty: HirType,
        is_mut: bool,
        val_region: Option<RegionId>,
        _span: Span,
    ) {
        let mode = ty.mode();
        let region_id = self.current_region();
        let binding = VarBinding {
            decl_id,
            name: name.clone(),
            ty,
            mode,
            is_mut,
            state: BindingState::Owned,
            region_id,
            val_region,
            needs_drop_flag: false,
            is_borrow_of: None,
            active_extra_borrows: Vec::new(),
            elem_borrows: Vec::new(),
            field_borrows: HashMap::new(),
            moved_fields: HashSet::new(),
        };
        self.vars.entry(name.clone()).or_default().push(binding);
        if let Some(top) = self.scopes.last_mut() {
            top.bindings.push(name);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_borrow_var_extra(
        &mut self,
        decl_id: NodeId,
        name: String,
        ty: HirType,
        is_mut: bool,
        val_region: Option<RegionId>,
        borrow_of: Option<BorrowTarget>,
        extra_borrows: Vec<BorrowTarget>,
        span: Span,
    ) {
        self.bind_var(decl_id, name.clone(), ty, is_mut, val_region, span);
        if let Some(b) = self.vars.get_mut(&name).and_then(|v| v.last_mut()) {
            b.is_borrow_of = borrow_of;
            b.active_extra_borrows = extra_borrows;
        }
    }

    fn pop_scope(&mut self, exit_span: Span) -> ScopeExitPlan {
        let frame = self.scopes.pop().expect("scope stack underflow");
        let mut aff_drops = Vec::new();
        for name in frame.bindings.into_iter().rev() {
            if let Some(stack) = self.vars.get_mut(&name) {
                if let Some(b) = stack.pop() {
                    if b.mode == Mode::Lin && b.state == BindingState::Owned {
                        let all_lin_fields_moved = match &b.ty {
                            HirType::Struct { fields, .. } if !b.moved_fields.is_empty() => fields
                                .iter()
                                .filter(|(_, ft, _)| ft.mode() == Mode::Lin)
                                .all(|(fnm, _, _)| b.moved_fields.contains(fnm)),
                            _ => false,
                        };
                        if !all_lin_fields_moved {
                            self.diag(
                                "E_LIN_LEAK",
                                format!("linear binding `{}` was not consumed before scope exit", b.name),
                                exit_span,
                                Some(b.decl_id),
                            );
                        }
                    } else if b.mode == Mode::Aff && b.state != BindingState::Moved {
                        aff_drops.push((b.decl_id, b.name, b.needs_drop_flag));
                    }
                }
            }
        }
        let mut exited_regions = Vec::new();
        if let ScopeKind::Region(rid) = frame.kind {
            exited_regions.push(rid);
        }
        ScopeExitPlan {
            aff_drops,
            exited_regions,
        }
    }

    /// Computes LIFO unwind plan for `return`, `break`, or `continue`, checking unconsumed `lin` bindings!
    fn compute_early_exit_plan(&mut self, to_function_root: bool, exit_span: Span, exit_node: NodeId) {
        let mut aff_drops = Vec::new();
        let mut exited_regions = Vec::new();
        let mut leaked_lins = Vec::new();

        for frame in self.scopes.iter().rev() {
            for name in frame.bindings.iter().rev() {
                if let Some(b) = self.vars.get(name).and_then(|s| s.last()) {
                    if b.mode == Mode::Lin && b.state == BindingState::Owned {
                        leaked_lins.push((b.name.clone(), b.decl_id));
                    } else if b.mode == Mode::Aff && b.state != BindingState::Moved {
                        aff_drops.push((b.decl_id, b.name.clone(), b.needs_drop_flag));
                    }
                }
            }
            if let ScopeKind::Region(rid) = frame.kind {
                exited_regions.push(rid);
            }
            if !to_function_root && frame.kind == ScopeKind::Loop {
                break;
            }
        }
        for (name, decl_id) in leaked_lins {
            self.diag(
                "E_LIN_LEAK",
                format!("linear binding `{}` leaked on early exit", name),
                exit_span,
                Some(decl_id),
            );
        }
        if !to_function_root {
            if let Some(entry) = self.loop_entry_stack.last().cloned() {
                for ((name, decl_id), entry_snap) in entry {
                    if let Some(b) = self.lookup_var(&name) {
                        let cur_moved: BTreeSet<String> = b.moved_fields.iter().cloned().collect();
                        if b.decl_id == decl_id
                            && (b.state != entry_snap.state || cur_moved != entry_snap.moved_fields)
                        {
                            if entry_snap.mode == Mode::Lin {
                                self.diag(
                                    "E_LIN_LEAK",
                                    format!(
                                        "loop early exit leaves outer linear binding `{}` in inconsistent state",
                                        name
                                    ),
                                    exit_span,
                                    Some(exit_node),
                                );
                            } else if entry_snap.mode == Mode::Aff {
                                self.diag(
                                    "E_USE_AFTER_MOVE",
                                    format!(
                                        "loop early exit after moving outer affine binding `{}`",
                                        name
                                    ),
                                    exit_span,
                                    Some(exit_node),
                                );
                            }
                        }
                    }
                }
            }
        }
        self.scope_exits.insert(
            exit_node,
            ScopeExitPlan {
                aff_drops,
                exited_regions,
            },
        );
    }

    fn lookup_var(&self, name: &str) -> Option<&VarBinding> {
        self.vars.get(name).and_then(|s| s.last())
    }

    fn lookup_var_mut(&mut self, name: &str) -> Option<&mut VarBinding> {
        self.vars.get_mut(name).and_then(|s| s.last_mut())
    }

    fn is_soa_zeroable_pod(&self, ty: &HirType, depth: usize) -> bool {
        if depth > 16 {
            return false;
        }
        let resolved = self.resolve_infer(ty);
        match resolved {
            HirType::Bool
            | HirType::Char
            | HirType::Int(_)
            | HirType::UInt(_)
            | HirType::Float(_)
            | HirType::Bit1
            | HirType::Trit2
            | HirType::Unit => true,
            HirType::Array { elem, .. } => self.is_soa_zeroable_pod(&elem, depth + 1),
            HirType::Tuple(elems) => elems
                .iter()
                .all(|e| self.is_soa_zeroable_pod(e, depth + 1)),
            HirType::Struct { mode, fields, .. } => {
                mode == Mode::Copy
                    && fields
                        .iter()
                        .all(|(_, ft, _)| self.is_soa_zeroable_pod(ft, depth + 1))
            }
            HirType::Enum { mode, variants, .. } => {
                mode == Mode::Copy
                    && !variants.is_empty()
                    && variants
                        .iter()
                        .all(|(_, pts)| pts.iter().all(|pt| self.is_soa_zeroable_pod(pt, depth + 1)))
            }
            HirType::Named(name) => {
                if self.soa_tables.contains_key(&name) {
                    return false;
                }
                if let Some((mode, fields)) = self.structs.get(&name).cloned() {
                    return mode == Mode::Copy
                        && fields
                            .iter()
                            .all(|(_, ft, _)| self.is_soa_zeroable_pod(ft, depth + 1));
                }
                if let Some((mode, variants)) = self.enums.get(&name).cloned() {
                    return mode == Mode::Copy
                        && !variants.is_empty()
                        && variants.iter().all(|(_, pts)| {
                            pts.iter().all(|pt| self.is_soa_zeroable_pod(pt, depth + 1))
                        });
                }
                if let Some(alias) = self.type_aliases.get(&name).cloned() {
                    return self.is_soa_zeroable_pod(&alias, depth + 1);
                }
                false
            }
            HirType::TypeParam { mode, .. } => mode == Mode::Copy,
            _ => false,
        }
    }

    fn active_borrows_of(&self, target_id: NodeId) -> Vec<ActiveBorrow> {
        let mut out = Vec::new();
        for stack in self.vars.values() {
            for b in stack {
                if b.state != BindingState::Moved {
                    if let Some(bt) = &b.is_borrow_of {
                        if bt.target_id == target_id {
                            out.push(ActiveBorrow {
                                borrower_id: b.decl_id,
                                target_id: bt.target_id,
                                target_name: b.name.clone(),
                                is_mut: bt.is_mut,
                                field_path: bt.field_path.clone(),
                                const_index: None,
                                dyn_index_node: None,
                                span: Span::default(),
                            });
                        }
                    }
                    for bt in &b.active_extra_borrows {
                        if bt.target_id == target_id {
                            out.push(ActiveBorrow {
                                borrower_id: b.decl_id,
                                target_id: bt.target_id,
                                target_name: b.name.clone(),
                                is_mut: bt.is_mut,
                                field_path: bt.field_path.clone(),
                                const_index: None,
                                dyn_index_node: None,
                                span: Span::default(),
                            });
                        }
                    }
                }
            }
        }
        out
    }

    fn borrow_excluded_ids_for_root(&self, root_name: &str) -> HashSet<NodeId> {
        let mut excl = HashSet::new();
        if let Some(b) = self.lookup_var(root_name) {
            excl.insert(b.decl_id);
            if let Some(bt) = &b.is_borrow_of {
                for &anc in &bt.ancestors {
                    excl.insert(anc);
                }
            }
        }
        excl
    }

    fn check_block(&mut self, block: &Block, expected_ret: Option<&HirType>) -> (HirType, u16) {
        self.check_block_with_consume(block, expected_ret, expected_ret.is_some())
    }

    fn check_block_with_consume(
        &mut self,
        block: &Block,
        expected_ret: Option<&HirType>,
        consume_tail: bool,
    ) -> (HirType, u16) {
        self.push_scope(ScopeKind::Block, self.current_region());
        let mut eff = effect::PURE;
        let mut diverges = false;

        let mut last_stmt_val_ty: Option<HirType> = None;
        let stmts_len = block.stmts.len();
        for (idx, stmt) in block.stmts.iter().enumerate() {
            if block.tail.is_none() && idx + 1 == stmts_len {
                match stmt {
                    Stmt::Unsafe { id, body, .. } => {
                        let (ty, b_eff) =
                            self.check_block_with_consume(body, expected_ret, consume_tail);
                        let eff_u = b_eff | effect::UNSAFE_OP;
                        self.record_node(*id, ty.clone(), eff_u);
                        eff |= eff_u;
                        if matches!(ty, HirType::Never) {
                            diverges = true;
                        } else {
                            last_stmt_val_ty = Some(ty);
                        }
                        continue;
                    }
                    Stmt::ParBlock { id, attrs, body, .. } => {
                        self.validate_attrs(attrs);
                        self.check_par_block_body(body);
                        let (ty, b_eff) =
                            self.check_block_with_consume(body, expected_ret, consume_tail);
                        let eff_p = b_eff | effect::PARALLEL_FORK;
                        self.record_node(*id, ty.clone(), eff_p);
                        eff |= eff_p;
                        if matches!(ty, HirType::Never) {
                            diverges = true;
                        } else {
                            last_stmt_val_ty = Some(ty);
                        }
                        continue;
                    }
                    _ => {}
                }
            }
            let (s_eff, s_div) = self.check_stmt_with_div(stmt);
            eff |= s_eff;
            if s_div {
                diverges = true;
            }
        }

        let res_ty = if let Some(tail) = &block.tail {
            let (ty, t_eff) = self.check_tail_stmt_with_consume(tail, expected_ret, consume_tail);
            eff |= t_eff;
            if !diverges {
                if let Some(exp) = expected_ret {
                    if !matches!(ty, HirType::Never) {
                        self.unify_infer(exp, &ty);
                    }
                }
            }
            if expected_ret == Some(&HirType::Unit) && ty.mode() == Mode::Lin {
                self.diag(
                    "E_LIN_LEAK",
                    "linear value returned from unit block is discarded without being consumed",
                    block.span,
                    Some(block.id),
                );
            }
            if diverges {
                HirType::Never
            } else {
                ty
            }
        } else if diverges {
            HirType::Never
        } else if let Some(last_ty) = last_stmt_val_ty {
            if let Some(exp) = expected_ret {
                self.unify_infer(exp, &last_ty);
            }
            if expected_ret == Some(&HirType::Unit) && last_ty.mode() == Mode::Lin {
                self.diag(
                    "E_LIN_LEAK",
                    "linear value returned from unit block is discarded without being consumed",
                    block.span,
                    Some(block.id),
                );
            }
            last_ty
        } else {
            HirType::Unit
        };

        // Record live borrow targets for the block's tail expression BEFORE `pop_scope` drops inner bindings!
        self.record_block_tail_borrows(block.id, block);
        let exit_plan = self.pop_scope(block.span);
        self.scope_exits.insert(block.id, exit_plan);
        self.record_node(block.id, res_ty.clone(), eff);
        (res_ty, eff)
    }

    fn lookup_expr_elem_borrows(&self, expr: &Expr) -> Option<Vec<Vec<BorrowTarget>>> {
        if let Some(eb) = self.expr_elem_borrows.get(&expr.id) {
            return Some(eb.clone());
        }
        match &expr.kind {
            ExprKind::Path(p) if p.segments.len() == 1 => self
                .lookup_var(&p.segments[0])
                .filter(|b| !b.elem_borrows.is_empty())
                .map(|b| b.elem_borrows.clone()),
            ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
                self.expr_elem_borrows.get(&b.id).cloned()
            }
            _ => None,
        }
    }

    fn lookup_expr_field_borrows(
        &self,
        expr: &Expr,
    ) -> Option<HashMap<String, Vec<BorrowTarget>>> {
        if let Some(fb) = self.expr_field_borrows.get(&expr.id) {
            return Some(fb.clone());
        }
        match &expr.kind {
            ExprKind::Path(p) if p.segments.len() == 1 => self
                .lookup_var(&p.segments[0])
                .filter(|b| !b.field_borrows.is_empty())
                .map(|b| b.field_borrows.clone()),
            ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
                self.expr_field_borrows.get(&b.id).cloned()
            }
            _ => None,
        }
    }

    fn record_block_tail_borrows(&mut self, block_id: NodeId, block: &Block) {
        let tail_expr = if let Some(tail) = &block.tail {
            if let TailStmt::Expr(e) = tail.as_ref() {
                Some(e)
            } else {
                None
            }
        } else if let Some(Stmt::Tail(TailStmt::Expr(e))) = block.stmts.last() {
            Some(e)
        } else {
            None
        };
        if let Some(te) = tail_expr {
            let mut bts = Vec::new();
            self.extract_all_borrow_targets(te, &mut bts);
            if !bts.is_empty() {
                self.expr_borrows.insert(block_id, bts);
            }
            if let Some(eb) = self.lookup_expr_elem_borrows(te) {
                self.expr_elem_borrows.insert(block_id, eb);
            }
            if let Some(fb) = self.lookup_expr_field_borrows(te) {
                self.expr_field_borrows.insert(block_id, fb);
            }
        }
    }

    fn check_stmt_with_div(&mut self, stmt: &Stmt) -> (u16, bool) {
        match stmt {
            Stmt::Tail(ts) => {
                let (ty, eff) = self.check_tail_stmt(ts, None);
                if matches!(ts, TailStmt::Expr(_)) && ty.mode() == Mode::Lin {
                    let sp = match ts {
                        TailStmt::Expr(e) => e.span,
                        _ => Span::default(),
                    };
                    self.diag(
                        "E_LIN_LEAK",
                        "linear value produced by expression statement is discarded without being consumed",
                        sp,
                        None,
                    );
                }
                let div = matches!(
                    ts,
                    TailStmt::Return { .. } | TailStmt::Break { .. } | TailStmt::Continue { .. }
                ) || matches!(ty, HirType::Never);
                (eff, div)
            }
            Stmt::Unsafe { id, body, .. } => {
                let (ty, b_eff) = self.check_block(body, None);
                let eff = b_eff | effect::UNSAFE_OP;
                self.record_node(*id, ty.clone(), eff);
                (eff, matches!(ty, HirType::Never))
            }
            _ => (self.check_stmt(stmt), false),
        }
    }

    fn check_stmt(&mut self, stmt: &Stmt) -> u16 {
        match stmt {
            Stmt::Tail(ts) => {
                let (ty, eff) = self.check_tail_stmt(ts, None);
                if matches!(ts, TailStmt::Expr(_)) && ty.mode() == Mode::Lin {
                    let sp = match ts {
                        TailStmt::Expr(e) => e.span,
                        _ => Span::default(),
                    };
                    self.diag(
                        "E_LIN_LEAK",
                        "linear value produced by expression statement is discarded without being consumed",
                        sp,
                        None,
                    );
                }
                eff
            }
            Stmt::ParBlock { id, attrs, body, .. } => {
                self.validate_attrs(attrs);
                self.check_par_block_body(body);
                let (_, b_eff) = self.check_block(body, None);
                let eff = b_eff | effect::PARALLEL_FORK;
                self.record_node(*id, HirType::Unit, eff);
                eff
            }
            Stmt::ParFor {
                id,
                attrs,
                var_id,
                var,
                var_span,
                iter,
                body,
                ..
            } => {
                self.validate_attrs(attrs);
                let (iter_ty, iter_eff) = self.check_expr(iter);
                let elem_ty = match iter_ty {
                    HirType::Range { elem, .. } => *elem,
                    _ => HirType::UInt(64),
                };
                let pre_loop = self.snapshot_loop_states();
                self.loop_entry_stack.push(pre_loop.clone());
                self.push_scope(ScopeKind::Loop, self.current_region());
                self.record_node(*var_id, elem_ty.clone(), effect::PURE);
                self.bind_var(*var_id, var.clone(), elem_ty, false, None, *var_span);
                self.check_par_loop_body(var, body);
                let (_, b_eff) = self.check_block(body, None);
                let exit = self.pop_scope(body.span);
                self.scope_exits.insert(*id, exit);
                self.loop_entry_stack.pop();
                self.verify_loop_invariance(&pre_loop, body.span);
                let eff = iter_eff | b_eff | effect::PARALLEL_FORK;
                self.record_node(*id, HirType::Unit, eff);
                eff
            }
            Stmt::For {
                id,
                attrs,
                var_id,
                var,
                var_span,
                iter,
                body,
                ..
            } => {
                self.validate_attrs(attrs);
                let (iter_ty, iter_eff) = self.check_expr(iter);
                let elem_ty = match iter_ty {
                    HirType::Range { elem, .. } => *elem,
                    _ => HirType::UInt(64),
                };
                let pre_loop = self.snapshot_loop_states();
                self.loop_entry_stack.push(pre_loop.clone());
                self.push_scope(ScopeKind::Loop, self.current_region());
                self.record_node(*var_id, elem_ty.clone(), effect::PURE);
                self.bind_var(*var_id, var.clone(), elem_ty, false, None, *var_span);
                let (_, b_eff) = self.check_block(body, None);
                let exit = self.pop_scope(body.span);
                self.scope_exits.insert(*id, exit);
                self.loop_entry_stack.pop();
                self.verify_loop_invariance(&pre_loop, body.span);
                let eff = iter_eff | b_eff;
                self.record_node(*id, HirType::Unit, eff);
                eff
            }
            Stmt::While { id, cond, body, .. } => {
                let pre_loop = self.snapshot_loop_states();
                self.loop_entry_stack.push(pre_loop.clone());
                let (c_ty, c_eff) = self.check_expr(cond);
                self.unify_infer(&c_ty, &HirType::Bool);
                let c_res = self.resolve_infer(&c_ty);
                if matches!(
                    c_res,
                    HirType::Int(_)
                        | HirType::UInt(_)
                        | HirType::Float(_)
                        | HirType::Str
                        | HirType::Char
                        | HirType::Unit
                        | HirType::Bit1
                        | HirType::Trit2
                ) {
                    self.diag(
                        "E_TYPE_MISMATCH",
                        format!("`while` condition must be `Bool`, got `{c_res:?}` (use an explicit comparison like `!= 0`)"),
                        cond.span,
                        Some(cond.id),
                    );
                }
                self.push_scope(ScopeKind::Loop, self.current_region());
                let (_, b_eff) = self.check_block(body, None);
                let exit = self.pop_scope(body.span);
                self.scope_exits.insert(*id, exit);
                self.loop_entry_stack.pop();
                self.verify_loop_invariance(&pre_loop, body.span);
                let eff = c_eff | b_eff;
                self.record_node(*id, HirType::Unit, eff);
                eff
            }
            Stmt::Unsafe { id, body, .. } => {
                let (ty, b_eff) = self.check_block(body, None);
                let eff = b_eff | effect::UNSAFE_OP;
                self.record_node(*id, ty, eff);
                eff
            }
        }
    }

    fn check_tail_stmt(&mut self, ts: &TailStmt, expected_ret: Option<&HirType>) -> (HirType, u16) {
        self.check_tail_stmt_with_consume(ts, expected_ret, expected_ret.is_some())
    }

    fn check_tail_stmt_with_consume(
        &mut self,
        ts: &TailStmt,
        expected_ret: Option<&HirType>,
        consume_tail: bool,
    ) -> (HirType, u16) {
        match ts {
            TailStmt::Let {
                id,
                attrs,
                is_mut,
                pattern,
                ty,
                init,
                ..
            } => {
                self.validate_attrs(attrs);
                let (init_ty, init_eff) = self.check_expr_with_mode(init, true);
                let final_ty = if let Some(ann) = ty {
                    let ann_ty = self.resolve_type_expr(ann, &HashMap::new(), &HashMap::new());
                    self.unify_infer(&ann_ty, &init_ty);
                    self.check_types_compatible(&ann_ty, &init_ty, init.span, *id);
                    self.check_contextual_int_literals(init, &ann_ty);
                    ann_ty
                } else {
                    let inferred = self.resolve_infer(&init_ty);
                    self.check_contextual_int_literals(init, &inferred);
                    inferred
                };
                let val_region = final_ty.region_bound();
                let borrow_of = self.extract_borrow_target(init);
                self.check_irrefutable_let_pattern(pattern);
                self.bind_pattern_with_init(pattern, &final_ty, *is_mut, val_region, borrow_of, Some(init));
                self.record_node(*id, HirType::Unit, init_eff);
                (HirType::Unit, init_eff)
            }
            TailStmt::Assign { id, span, lhs, op, rhs } => {
                let (rhs_ty, rhs_eff) = self.check_expr_with_mode(rhs, true);
                let mut rhs_borrows = Vec::new();
                let mut rhs_elem_borrows = None;
                let mut rhs_field_borrows = None;
                if *op == AssignOp::Assign && matches!(&lhs.kind, ExprKind::Path(p) if p.segments.len() == 1) {
                    self.extract_all_borrow_targets(rhs, &mut rhs_borrows);
                    rhs_elem_borrows = self.lookup_expr_elem_borrows(rhs);
                    rhs_field_borrows = self.lookup_expr_field_borrows(rhs);
                }
                let (lhs_eff, lhs_target_ty) = self.check_assign_lhs(lhs, *op, &rhs_ty, *span);
                if let Some(ref target_ty) = lhs_target_ty {
                    self.check_contextual_int_literals(rhs, target_ty);
                }
                if *op == AssignOp::Assign {
                    if let ExprKind::Path(p) = &lhs.kind {
                        if p.segments.len() == 1 {
                            if let Some(vm) = self.lookup_var_mut(&p.segments[0]) {
                                // Conservatively accumulate reassigned borrows so conditional
                                // reassignments (`if c { s = ents.px }`) never drop aliases
                                // in subsequent borrow checks or `par for` alias detection!
                                for bt in rhs_borrows {
                                    let already = vm.is_borrow_of.as_ref() == Some(&bt)
                                        || vm.active_extra_borrows.contains(&bt);
                                    if !already {
                                        if vm.is_borrow_of.is_none() {
                                            vm.is_borrow_of = Some(bt);
                                        } else {
                                            vm.active_extra_borrows.push(bt);
                                        }
                                    }
                                }
                                if let Some(eb) = rhs_elem_borrows {
                                    if vm.elem_borrows.len() == eb.len() {
                                        for (dst, src) in vm.elem_borrows.iter_mut().zip(eb.into_iter()) {
                                            for bt in src {
                                                if !dst.contains(&bt) {
                                                    dst.push(bt);
                                                }
                                            }
                                        }
                                    } else {
                                        vm.elem_borrows = eb;
                                    }
                                }
                                if let Some(fb) = rhs_field_borrows {
                                    for (k, v) in fb {
                                        let entry = vm.field_borrows.entry(k).or_default();
                                        for bt in v {
                                            if !entry.contains(&bt) {
                                                entry.push(bt);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let eff = rhs_eff | lhs_eff | effect::MEM_WRITE;
                self.record_node(*id, HirType::Unit, eff);
                (HirType::Unit, eff)
            }
            TailStmt::Return { id, span, value } => {
                let expected_ret_eff = expected_ret.cloned().or_else(|| self.current_fn_ret.clone());
                let (ty, eff) = if let Some(v) = value {
                    let (vty, veff) = self.check_expr_with_mode(v, true);
                    if let Some(r) = vty.region_bound() {
                        if r != 0 && r < 10000 {
                            self.diag(
                                "E_REGION_ESCAPE",
                                "cannot return value bound to lexical region",
                                *span,
                                Some(*id),
                            );
                        }
                    }
                    if let Some(exp) = &expected_ret_eff {
                        self.unify_infer(exp, &vty);
                        self.check_types_compatible(exp, &vty, *span, *id);
                        self.check_contextual_int_literals(v, exp);
                    }
                    (vty, veff)
                } else {
                    if let Some(exp) = &expected_ret_eff {
                        self.check_types_compatible(exp, &HirType::Unit, *span, *id);
                    }
                    (HirType::Unit, effect::PURE)
                };
                self.compute_early_exit_plan(true, *span, *id);
                self.record_node(*id, ty, eff);
                (HirType::Never, eff)
            }
            TailStmt::Break { id, span, value } => {
                let (ty, eff) = if let Some(v) = value {
                    self.check_expr_with_mode(v, true)
                } else {
                    (HirType::Unit, effect::PURE)
                };
                self.compute_early_exit_plan(false, *span, *id);
                self.record_node(*id, ty, eff);
                (HirType::Never, eff)
            }
            TailStmt::Continue { id, span } => {
                self.compute_early_exit_plan(false, *span, *id);
                self.record_node(*id, HirType::Unit, effect::PURE);
                (HirType::Never, effect::PURE)
            }
            TailStmt::Invariant { id, cond, .. } | TailStmt::Assert { id, cond, .. } => {
                let (_, eff) = self.check_expr(cond);
                self.record_node(*id, HirType::Bool, eff);
                (HirType::Unit, eff)
            }
            TailStmt::Expr(e) => {
                self.check_expr_with_mode(e, consume_tail || expected_ret.is_some())
            }
        }
    }

    fn extract_field_path(&self, expr: &Expr) -> Vec<String> {
        match &expr.kind {
            ExprKind::FieldAccess { target, field } => {
                let mut path = self.extract_field_path(target);
                path.push(field.clone());
                path
            }
            ExprKind::Index { target, .. }
            | ExprKind::Cast { expr: target, .. }
            | ExprKind::Unary {
                op: UnaryOp::Deref | UnaryOp::Ref | UnaryOp::RefMut,
                expr: target,
            } => self.extract_field_path(target),
            ExprKind::Path(p) if p.segments.len() == 1 => self
                .lookup_var(&p.segments[0])
                .and_then(|b| b.is_borrow_of.as_ref().map(|bt| bt.field_path.clone()))
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    fn type_can_hold_borrow(&self, ty: &HirType) -> bool {
        let resolved = self.resolve_infer(ty);
        match resolved {
            HirType::Unit
            | HirType::Bool
            | HirType::Int(_)
            | HirType::UInt(_)
            | HirType::Float(_)
            | HirType::Bit1
            | HirType::Trit2
            | HirType::Str
            | HirType::Char
            | HirType::QBit
            | HirType::Never
            | HirType::QReg { .. }
            | HirType::Tensor { .. }
            | HirType::Mps { .. } => false,
            HirType::Tuple(ts) => ts.iter().any(|t| self.type_can_hold_borrow(t)),
            HirType::Array { elem, .. } => self.type_can_hold_borrow(&elem),
            _ => true,
        }
    }

    fn expr_type_can_hold_borrow(&self, expr_id: NodeId) -> bool {
        match self.node_types.get(&expr_id) {
            Some(ty) => self.type_can_hold_borrow(ty),
            None => true,
        }
    }

    fn extract_borrow_target(&self, expr: &Expr) -> Option<BorrowTarget> {
        self.extract_borrow_target_inner(expr, false)
    }

    fn extract_borrow_target_inner(&self, expr: &Expr, in_place: bool) -> Option<BorrowTarget> {
        match &expr.kind {
            ExprKind::Unary {
                op: UnaryOp::Ref | UnaryOp::RefMut,
                expr: inner,
            } => {
                let is_mut = matches!(
                    expr.kind,
                    ExprKind::Unary {
                        op: UnaryOp::RefMut,
                        ..
                    }
                );
                let field_path = self.extract_field_path(inner);
                if let Some(bt) = self.extract_borrow_target_inner(inner, true) {
                    let merged = if field_path.is_empty() {
                        bt.field_path
                    } else {
                        field_path
                    };
                    let mut ancestors = bt.ancestors;
                    if let Some(root) = self.root_var_name(inner) {
                        if let Some(rb) = self.lookup_var(&root) {
                            if !ancestors.contains(&rb.decl_id) {
                                ancestors.push(rb.decl_id);
                            }
                        }
                    }
                    return Some(BorrowTarget {
                        target_id: bt.target_id,
                        is_mut,
                        field_path: merged,
                        ancestors,
                    });
                }
                let root = self.root_var_name(inner)?;
                let b = self.lookup_var(&root)?;
                Some(BorrowTarget {
                    target_id: b.decl_id,
                    is_mut,
                    field_path,
                    ancestors: Vec::new(),
                })
            }
            ExprKind::Unary {
                op: UnaryOp::Deref,
                expr: inner,
            } => {
                if in_place || self.expr_type_can_hold_borrow(expr.id) {
                    self.extract_borrow_target_inner(inner, in_place)
                } else {
                    None
                }
            }
            ExprKind::Path(p) if p.segments.len() == 1 => {
                self.lookup_var(&p.segments[0])
                    .and_then(|b| b.is_borrow_of.clone())
            }
            ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
                if let Some(bts) = self.expr_borrows.get(&expr.id).or_else(|| self.expr_borrows.get(&b.id)) {
                    if let Some(first) = bts.first() {
                        return Some(first.clone());
                    }
                }
                if let Some(tail) = &b.tail {
                    if let TailStmt::Expr(e) = tail.as_ref() {
                        return self.extract_borrow_target_inner(e, in_place);
                    }
                } else if let Some(Stmt::Tail(TailStmt::Expr(e))) = b.stmts.last() {
                    return self.extract_borrow_target_inner(e, in_place);
                }
                None
            }
            ExprKind::If { .. } => {
                let mut cur = expr;
                while let ExprKind::If {
                    then_block,
                    else_branch,
                    ..
                } = &cur.kind
                {
                    if let Some(bts) = self.expr_borrows.get(&cur.id) {
                        if let Some(first) = bts.first() {
                            return Some(first.clone());
                        }
                    }
                    if let Some(tail) = &then_block.tail {
                        if let TailStmt::Expr(e) = tail.as_ref() {
                            if let Some(bt) = self.extract_borrow_target_inner(e, in_place) {
                                return Some(bt);
                            }
                        }
                    } else if let Some(Stmt::Tail(TailStmt::Expr(e))) = then_block.stmts.last() {
                        if let Some(bt) = self.extract_borrow_target_inner(e, in_place) {
                            return Some(bt);
                        }
                    }
                    match else_branch {
                        Some(ElseBranch::Block(eb_blk)) => {
                            if let Some(tail) = &eb_blk.tail {
                                if let TailStmt::Expr(e) = tail.as_ref() {
                                    return self.extract_borrow_target_inner(e, in_place);
                                }
                            } else if let Some(Stmt::Tail(TailStmt::Expr(e))) = eb_blk.stmts.last()
                            {
                                return self.extract_borrow_target_inner(e, in_place);
                            }
                            break;
                        }
                        Some(ElseBranch::If(ie)) => {
                            cur = ie;
                        }
                        None => break,
                    }
                }
                None
            }
            ExprKind::Match { arms, .. } => {
                if let Some(bts) = self.expr_borrows.get(&expr.id) {
                    if let Some(first) = bts.first() {
                        return Some(first.clone());
                    }
                }
                for arm in arms {
                    if let Some(bt) = self.extract_borrow_target_inner(&arm.body, in_place) {
                        return Some(bt);
                    }
                }
                None
            }
            ExprKind::Call { callee, args, .. } => {
                if let Some(bts) = self.expr_borrows.get(&expr.id) {
                    if let Some(first) = bts.first() {
                        return Some(first.clone());
                    }
                }
                if let ExprKind::Path(p) = &callee.kind {
                    if let Some(fi) = self.fns.get(&p.as_joined()) {
                        for &idx in &fi.ret_region_from_params {
                            if let Some(arg) = args.get(idx) {
                                if let Some(bt) = self.extract_borrow_target_inner(&arg.value, false) {
                                    return Some(bt);
                                }
                            }
                        }
                    }
                }
                None
            }
            ExprKind::Cast { expr: inner, .. } => {
                if in_place || self.expr_type_can_hold_borrow(expr.id) {
                    self.extract_borrow_target_inner(inner, in_place)
                } else {
                    None
                }
            }
            ExprKind::Index { target: inner, .. } => {
                if in_place || self.expr_type_can_hold_borrow(expr.id) {
                    self.extract_borrow_target_inner(inner, in_place)
                } else {
                    None
                }
            }
            ExprKind::FieldAccess { target: inner, field } => {
                if field == "len" {
                    return None;
                }
                let is_soa_col = self
                    .node_types
                    .get(&expr.id)
                    .is_some_and(|t| matches!(t, HirType::RefSlice { .. }))
                    || self
                        .node_types
                        .get(&inner.id)
                        .is_some_and(|t| self.resolve_soa_for_field(t).is_some());
                if !in_place && !is_soa_col && !self.expr_type_can_hold_borrow(expr.id) {
                    return None;
                }
                if !is_soa_col {
                    if let Some(fb) = self.lookup_expr_field_borrows(inner) {
                        if let Some(field_bts) = fb.get(field) {
                            if let Some(first) = field_bts.first() {
                                return Some(first.clone());
                            }
                        }
                    }
                }
                if let Some(mut bt) = self.extract_borrow_target_inner(inner, in_place) {
                    bt.field_path.push(field.clone());
                    if is_soa_col {
                        bt.is_mut = false;
                    }
                    return Some(bt);
                }
                if is_soa_col {
                    if let Some(root) = self.root_var_name(inner) {
                        if let Some(b) = self.lookup_var(&root) {
                            let tid = b
                                .is_borrow_of
                                .as_ref()
                                .map(|bt| bt.target_id)
                                .unwrap_or(b.decl_id);
                            return Some(BorrowTarget {
                                target_id: tid,
                                is_mut: false,
                                field_path: self.extract_field_path(expr),
                                ancestors: Vec::new(),
                            });
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn extract_all_borrow_targets(&self, expr: &Expr, out: &mut Vec<BorrowTarget>) {
        if let Some(recorded) = self.expr_borrows.get(&expr.id) {
            if !recorded.is_empty() {
                for bt in recorded {
                    if !out.contains(bt) {
                        out.push(bt.clone());
                    }
                }
                return;
            }
        }
        match &expr.kind {
            ExprKind::Closure { .. } => {
                if let Some(cbs) = self.closure_captured_borrows.get(&expr.id) {
                    for bt in cbs {
                        if !out.contains(bt) {
                            out.push(bt.clone());
                        }
                    }
                }
            }
            ExprKind::Path(p) if p.segments.len() == 1 => {
                if let Some(b) = self.lookup_var(&p.segments[0]) {
                    if let Some(bt) = &b.is_borrow_of {
                        if !out.contains(bt) {
                            out.push(bt.clone());
                        }
                    }
                    for bt in &b.active_extra_borrows {
                        if !out.contains(bt) {
                            out.push(bt.clone());
                        }
                    }
                }
            }
            ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
                if let Some(recorded) = self.expr_borrows.get(&b.id) {
                    for bt in recorded {
                        if !out.contains(bt) {
                            out.push(bt.clone());
                        }
                    }
                    return;
                }
                if let Some(tail) = &b.tail {
                    if let TailStmt::Expr(e) = tail.as_ref() {
                        self.extract_all_borrow_targets(e, out);
                    }
                } else if let Some(Stmt::Tail(TailStmt::Expr(e))) = b.stmts.last() {
                    self.extract_all_borrow_targets(e, out);
                }
            }
            ExprKind::If { .. } => {
                let mut cur = expr;
                while let ExprKind::If {
                    then_block,
                    else_branch,
                    ..
                } = &cur.kind
                {
                    if let Some(recorded) = self.expr_borrows.get(&then_block.id) {
                        for bt in recorded {
                            if !out.contains(bt) {
                                out.push(bt.clone());
                            }
                        }
                    } else if let Some(tail) = &then_block.tail {
                        if let TailStmt::Expr(e) = tail.as_ref() {
                            self.extract_all_borrow_targets(e, out);
                        }
                    } else if let Some(Stmt::Tail(TailStmt::Expr(e))) = then_block.stmts.last() {
                        self.extract_all_borrow_targets(e, out);
                    }
                    match else_branch {
                        Some(ElseBranch::Block(b)) => {
                            if let Some(recorded) = self.expr_borrows.get(&b.id) {
                                for bt in recorded {
                                    if !out.contains(bt) {
                                        out.push(bt.clone());
                                    }
                                }
                            } else if let Some(tail) = &b.tail {
                                if let TailStmt::Expr(e) = tail.as_ref() {
                                    self.extract_all_borrow_targets(e, out);
                                }
                            } else if let Some(Stmt::Tail(TailStmt::Expr(e))) = b.stmts.last() {
                                self.extract_all_borrow_targets(e, out);
                            }
                            break;
                        }
                        Some(ElseBranch::If(e)) => {
                            cur = e;
                        }
                        None => break,
                    }
                }
            }
            ExprKind::Match { arms, .. } => {
                for arm in arms {
                    if let Some(recorded) = self.expr_borrows.get(&arm.id) {
                        for bt in recorded {
                            if !out.contains(bt) {
                                out.push(bt.clone());
                            }
                        }
                    } else {
                        self.extract_all_borrow_targets(&arm.body, out);
                    }
                }
            }
            ExprKind::FieldAccess { target, field } if field != "len" => {
                let is_soa_col = self
                    .node_types
                    .get(&expr.id)
                    .is_some_and(|t| matches!(t, HirType::RefSlice { .. }))
                    || self
                        .node_types
                        .get(&target.id)
                        .is_some_and(|t| self.resolve_soa_for_field(t).is_some());
                if !is_soa_col {
                    if let Some(fb) = self.lookup_expr_field_borrows(target) {
                        if let Some(field_bts) = fb.get(field) {
                            for bt in field_bts {
                                if !out.contains(bt) {
                                    out.push(bt.clone());
                                }
                            }
                            return;
                        }
                    }
                    if self.expr_type_can_hold_borrow(expr.id) {
                        self.extract_all_borrow_targets(target, out);
                        return;
                    }
                }
                if let Some(bt) = self.extract_borrow_target(expr) {
                    if !out.contains(&bt) {
                        out.push(bt);
                    }
                }
            }
            ExprKind::Call { callee, args, .. } => {
                if let ExprKind::Path(p) = &callee.kind {
                    let cname = p.as_joined();
                    if let Some(fi) = self.fns.get(&cname) {
                        for &idx in &fi.ret_region_from_params {
                            if let Some(arg) = args.get(idx) {
                                self.extract_all_borrow_targets(&arg.value, out);
                            }
                        }
                        return;
                    }
                    let is_ctor = self.struct_defs.contains_key(&cname)
                        || cname
                            .split_once("::")
                            .is_some_and(|(en, _)| self.enum_defs.contains_key(en));
                    if is_ctor {
                        for a in args {
                            self.extract_all_borrow_targets(&a.value, out);
                        }
                        return;
                    }
                }
                if let Some(bt) = self.extract_borrow_target(expr) {
                    if !out.contains(&bt) {
                        out.push(bt);
                    }
                }
            }
            ExprKind::Tuple(es) | ExprKind::Array(es) => {
                for e in es {
                    self.extract_all_borrow_targets(e, out);
                }
            }
            _ => {
                if let Some(bt) = self.extract_borrow_target(expr) {
                    if !out.contains(&bt) {
                        out.push(bt);
                    }
                }
            }
        }
    }

    fn check_irrefutable_let_pattern(&mut self, pat: &Pattern) {
        match &pat.kind {
            PatternKind::Int { .. }
            | PatternKind::Char(_)
            | PatternKind::Bool(_)
            | PatternKind::VariantTuple { .. } => {
                self.diag(
                    "E_TYPE_MISMATCH",
                    "refutable pattern in local `let` binding",
                    pat.span,
                    Some(pat.id),
                );
            }
            PatternKind::Tuple(sub_pats) => {
                for sp in sub_pats {
                    self.check_irrefutable_let_pattern(sp);
                }
            }
            PatternKind::Path(p) if p.segments.len() > 1 => {
                self.diag(
                    "E_TYPE_MISMATCH",
                    "refutable path pattern in local `let` binding",
                    pat.span,
                    Some(pat.id),
                );
            }
            PatternKind::Path(_) | PatternKind::Wildcard => {}
        }
    }

    fn bind_pattern(
        &mut self,
        pat: &Pattern,
        ty: &HirType,
        is_mut: bool,
        val_region: Option<RegionId>,
        borrow_of: Option<BorrowTarget>,
    ) {
        self.bind_pattern_with_init(pat, ty, is_mut, val_region, borrow_of, None);
    }

    fn bind_pattern_with_init(
        &mut self,
        pat: &Pattern,
        ty: &HirType,
        is_mut: bool,
        val_region: Option<RegionId>,
        borrow_of: Option<BorrowTarget>,
        init_expr: Option<&Expr>,
    ) {
        self.record_node(pat.id, ty.clone(), effect::PURE);
        match &pat.kind {
            PatternKind::Path(p) if p.segments.len() == 1 => {
                let name = p.segments[0].clone();
                let mut extra = Vec::new();
                let mut eb = Vec::new();
                let mut fb = HashMap::new();
                if let Some(ie) = init_expr {
                    self.extract_all_borrow_targets(ie, &mut extra);
                    if let Some(elem_b) = self.lookup_expr_elem_borrows(ie) {
                        eb = elem_b;
                    }
                    if let Some(field_b) = self.lookup_expr_field_borrows(ie) {
                        fb = field_b;
                    }
                }
                let primary = borrow_of.or_else(|| {
                    if !extra.is_empty() {
                        Some(extra.remove(0))
                    } else {
                        None
                    }
                });
                if let Some(ref pbt) = primary {
                    extra.retain(|b| b != pbt);
                }
                self.bind_borrow_var_extra(
                    pat.id,
                    name.clone(),
                    ty.clone(),
                    is_mut,
                    val_region,
                    primary,
                    extra,
                    pat.span,
                );
                if !eb.is_empty() || !fb.is_empty() {
                    if let Some(b) = self.vars.get_mut(&name).and_then(|v| v.last_mut()) {
                        b.elem_borrows = eb;
                        b.field_borrows = fb;
                    }
                }
            }
            PatternKind::Tuple(sub_pats) => {
                let elem_tys: Vec<HirType> = match ty {
                    HirType::Tuple(ts) if ts.len() == sub_pats.len() => ts.clone(),
                    _ => sub_pats.iter().map(|_| self.fresh_infer()).collect(),
                };
                let init_elems: Option<&[Expr]> = init_expr.and_then(|e| match &e.kind {
                    ExprKind::Tuple(es) if es.len() == sub_pats.len() => Some(es.as_slice()),
                    _ => None,
                });
                let tracked_elem_borrows = init_expr
                    .and_then(|e| self.lookup_expr_elem_borrows(e))
                    .filter(|eb| eb.len() == sub_pats.len());
                let mut fallback_borrows = Vec::new();
                if init_elems.is_none() && tracked_elem_borrows.is_none() {
                    if let Some(ie) = init_expr {
                        self.extract_all_borrow_targets(ie, &mut fallback_borrows);
                    } else if let Some(ref bt) = borrow_of {
                        fallback_borrows.push(bt.clone());
                    }
                }
                for (idx, (sp, ety)) in sub_pats.iter().zip(elem_tys.iter()).enumerate() {
                    if let Some(sub_init) = init_elems.and_then(|es| es.get(idx)) {
                        let sub_borrow = self.extract_borrow_target(sub_init);
                        self.bind_pattern_with_init(
                            sp,
                            ety,
                            is_mut,
                            ety.region_bound().or(val_region),
                            sub_borrow,
                            Some(sub_init),
                        );
                    } else if let Some(ref eb_list) = tracked_elem_borrows {
                        let elem_bts = &eb_list[idx];
                        let sub_borrow = elem_bts.first().cloned();
                        self.bind_pattern_with_extra_borrows(
                            sp,
                            ety,
                            is_mut,
                            ety.region_bound().or(val_region),
                            sub_borrow,
                            if elem_bts.len() > 1 { elem_bts[1..].to_vec() } else { Vec::new() },
                        );
                    } else if self.type_can_hold_borrow(ety) && !fallback_borrows.is_empty() {
                        let sub_borrow = fallback_borrows.first().cloned();
                        let extra = if fallback_borrows.len() > 1 {
                            fallback_borrows[1..].to_vec()
                        } else {
                            Vec::new()
                        };
                        self.bind_pattern_with_extra_borrows(
                            sp,
                            ety,
                            is_mut,
                            ety.region_bound().or(val_region),
                            sub_borrow,
                            extra,
                        );
                    } else {
                        self.bind_pattern_with_init(
                            sp,
                            ety,
                            is_mut,
                            ety.region_bound().or(val_region),
                            None,
                            None,
                        );
                    }
                }
            }
            PatternKind::VariantTuple { path, patterns } => {
                let vname = path.segments.last().map(String::as_str).unwrap_or("");
                let payload_tys: Vec<HirType> = match ty {
                    HirType::Enum { variants, .. } => variants
                        .iter()
                        .find(|(vn, _)| vn == vname)
                        .map(|(_, ps)| ps.clone())
                        .unwrap_or_default(),
                    _ => Vec::new(),
                };
                let mut parent_borrows = Vec::new();
                if let Some(ie) = init_expr {
                    self.extract_all_borrow_targets(ie, &mut parent_borrows);
                } else if let Some(ref bt) = borrow_of {
                    parent_borrows.push(bt.clone());
                }
                for (i, sp) in patterns.iter().enumerate() {
                    let ft = payload_tys.get(i).cloned().unwrap_or_else(|| self.fresh_infer());
                    if self.type_can_hold_borrow(&ft) && !parent_borrows.is_empty() {
                        let primary = parent_borrows.first().cloned();
                        let extra = if parent_borrows.len() > 1 {
                            parent_borrows[1..].to_vec()
                        } else {
                            Vec::new()
                        };
                        self.bind_pattern_with_extra_borrows(
                            sp,
                            &ft,
                            is_mut,
                            ft.region_bound().or(val_region),
                            primary,
                            extra,
                        );
                    } else {
                        self.bind_pattern(sp, &ft, is_mut, ft.region_bound().or(val_region), None);
                    }
                }
            }
            PatternKind::Int { value, suffix, raw } => {
                let _ = self.validate_int_literal(
                    *value,
                    suffix.as_deref(),
                    raw,
                    false,
                    pat.span,
                    pat.id,
                );
                if suffix.is_none() {
                    self.validate_unsuffixed_int_for_type(
                        *value,
                        raw,
                        false,
                        ty,
                        pat.span,
                        pat.id,
                    );
                }
                if ty.mode() == Mode::Lin {
                    self.diag(
                        "E_LIN_LEAK",
                        "cannot discard linear value with wildcard or literal pattern",
                        pat.span,
                        Some(pat.id),
                    );
                }
            }
            PatternKind::Wildcard | PatternKind::Char(_) | PatternKind::Bool(_) => {
                if ty.mode() == Mode::Lin {
                    self.diag(
                        "E_LIN_LEAK",
                        "cannot discard linear value with wildcard or literal pattern",
                        pat.span,
                        Some(pat.id),
                    );
                }
            }
            _ => {}
        }
    }

    fn bind_pattern_with_extra_borrows(
        &mut self,
        pat: &Pattern,
        ty: &HirType,
        is_mut: bool,
        val_region: Option<RegionId>,
        borrow_of: Option<BorrowTarget>,
        extra_borrows: Vec<BorrowTarget>,
    ) {
        self.record_node(pat.id, ty.clone(), effect::PURE);
        match &pat.kind {
            PatternKind::Path(p) if p.segments.len() == 1 => {
                let mut extra = extra_borrows;
                if let Some(ref pbt) = borrow_of {
                    extra.retain(|b| b != pbt);
                }
                self.bind_borrow_var_extra(
                    pat.id,
                    p.segments[0].clone(),
                    ty.clone(),
                    is_mut,
                    val_region,
                    borrow_of,
                    extra,
                    pat.span,
                );
            }
            PatternKind::Tuple(sub_pats) => {
                let elem_tys: Vec<HirType> = match ty {
                    HirType::Tuple(ts) if ts.len() == sub_pats.len() => ts.clone(),
                    _ => sub_pats.iter().map(|_| self.fresh_infer()).collect(),
                };
                for (sp, ety) in sub_pats.iter().zip(elem_tys.iter()) {
                    if self.type_can_hold_borrow(ety) {
                        self.bind_pattern_with_extra_borrows(
                            sp,
                            ety,
                            is_mut,
                            ety.region_bound().or(val_region),
                            borrow_of.clone(),
                            extra_borrows.clone(),
                        );
                    } else {
                        self.bind_pattern(
                            sp,
                            ety,
                            is_mut,
                            ety.region_bound().or(val_region),
                            None,
                        );
                    }
                }
            }
            PatternKind::VariantTuple { path, patterns } => {
                let vname = path.segments.last().map(String::as_str).unwrap_or("");
                let payload_tys: Vec<HirType> = match ty {
                    HirType::Enum { variants, .. } => variants
                        .iter()
                        .find(|(vn, _)| vn == vname)
                        .map(|(_, ps)| ps.clone())
                        .unwrap_or_default(),
                    _ => Vec::new(),
                };
                for (i, sp) in patterns.iter().enumerate() {
                    let ft = payload_tys.get(i).cloned().unwrap_or_else(|| self.fresh_infer());
                    if self.type_can_hold_borrow(&ft) {
                        self.bind_pattern_with_extra_borrows(
                            sp,
                            &ft,
                            is_mut,
                            ft.region_bound().or(val_region),
                            borrow_of.clone(),
                            extra_borrows.clone(),
                        );
                    } else {
                        self.bind_pattern(sp, &ft, is_mut, ft.region_bound().or(val_region), None);
                    }
                }
            }
            _ => {
                self.bind_pattern_with_init(pat, ty, is_mut, val_region, borrow_of, None);
            }
        }
    }


    fn resolve_struct_for_field(
        &self,
        ty: &HirType,
    ) -> Option<(String, Vec<(String, HirType, bool)>)> {
        let mut cur = self.resolve_infer(ty);
        for _ in 0..16 {
            match cur {
                HirType::Struct { name, fields, .. } => return Some((name, fields)),
                HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => {
                    cur = self.resolve_infer(&inner);
                }
                HirType::Named(name) => {
                    if let Some((_, fields)) = self.structs.get(&name) {
                        return Some((name, fields.clone()));
                    } else if let Some(alias) = self.type_aliases.get(&name) {
                        cur = self.resolve_infer(alias);
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        None
    }

    fn resolve_soa_for_field(
        &self,
        ty: &HirType,
    ) -> Option<(String, Vec<(String, HirType, bool, bool)>, Option<RegionId>)> {
        let mut cur = self.resolve_infer(ty);
        let mut reg = cur.region_bound();
        for _ in 0..16 {
            match cur {
                HirType::SoaTable {
                    name,
                    fields,
                    region,
                    ..
                } => return Some((name, fields, region.or(reg))),
                HirType::Ref { region, inner } | HirType::MutRef { region, inner } => {
                    reg = region.or(reg);
                    cur = self.resolve_infer(&inner);
                }
                HirType::Named(name) => {
                    if let Some((_, fields)) = self.soa_tables.get(&name) {
                        return Some((name, fields.clone(), reg));
                    } else if let Some(alias) = self.type_aliases.get(&name) {
                        cur = self.resolve_infer(alias);
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        None
    }

    fn resolve_slice_or_array_for_len(&self, ty: &HirType) -> bool {
        let mut cur = self.resolve_infer(ty);
        for _ in 0..16 {
            match cur {
                HirType::Slice { .. } | HirType::RefSlice { .. } | HirType::Array { .. } => {
                    return true;
                }
                HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => {
                    cur = self.resolve_infer(&inner);
                }
                HirType::Named(name) => {
                    if let Some(alias) = self.type_aliases.get(&name) {
                        cur = self.resolve_infer(alias);
                    } else {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        false
    }

    fn place_immut_violation(&self, expr: &Expr) -> Option<String> {
        match &expr.kind {
            ExprKind::Index { target, .. } | ExprKind::FieldAccess { target, .. } => {
                if let Some(tty) = self.node_types.get(&target.id).map(|t| self.resolve_infer(t)) {
                    match tty {
                        HirType::MutRef { .. }
                        | HirType::RefSlice { is_mut: true, .. }
                        | HirType::Ptr { is_mut: true, .. } => return None,
                        HirType::Ref { .. }
                        | HirType::RefSlice { is_mut: false, .. }
                        | HirType::Ptr { is_mut: false, .. } => {
                            return Some("immutable reference".to_string());
                        }
                        _ => {}
                    }
                }
                self.place_immut_violation(target)
            }
            ExprKind::Unary {
                op: UnaryOp::Deref,
                expr: target,
            } => {
                if let Some(tty) = self.node_types.get(&target.id).map(|t| self.resolve_infer(t)) {
                    match tty {
                        HirType::MutRef { .. }
                        | HirType::RefSlice { is_mut: true, .. }
                        | HirType::Ptr { is_mut: true, .. } => return None,
                        HirType::Ref { .. }
                        | HirType::RefSlice { is_mut: false, .. }
                        | HirType::Ptr { is_mut: false, .. } => {
                            return Some("immutable reference".to_string());
                        }
                        _ => {}
                    }
                }
                self.place_immut_violation(target)
            }
            ExprKind::Path(p) if p.segments.len() == 1 => {
                let name = &p.segments[0];
                if let Some(b) = self.lookup_var(name) {
                    let rty = self.resolve_infer(&b.ty);
                    match rty {
                        HirType::MutRef { .. }
                        | HirType::RefSlice { is_mut: true, .. }
                        | HirType::Ptr { is_mut: true, .. } => None,
                        HirType::Ref { .. }
                        | HirType::RefSlice { is_mut: false, .. }
                        | HirType::Ptr { is_mut: false, .. } => {
                            Some(format!("immutable reference `{name}`"))
                        }
                        _ => {
                            if !b.is_mut {
                                Some(format!("immutable binding `{name}`"))
                            } else {
                                None
                            }
                        }
                    }
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn check_assign_lhs(
        &mut self,
        lhs: &Expr,
        op: AssignOp,
        rhs_ty: &HirType,
        span: Span,
    ) -> (u16, Option<HirType>) {
        match &lhs.kind {
            ExprKind::Path(p) if p.segments.len() == 1 => {
                let name = &p.segments[0];
                if let Some(b) = self.lookup_var(name).cloned() {
                    if !b.is_mut {
                        self.diag(
                            "E_IMMUT_ASSIGN",
                            format!("cannot assign to immutable binding `{}`", name),
                            span,
                            Some(lhs.id),
                        );
                    }
                    if op == AssignOp::Assign {
                        if !self.active_borrows_of(b.decl_id).is_empty() {
                            self.diag(
                                "E_BORROW_ALIAS",
                                format!("cannot overwrite `{}` while it is borrowed", name),
                                span,
                                Some(lhs.id),
                            );
                        }
                        // Reassignment rules:
                        // - Overwriting Owned lin => E_LIN_LEAK
                        // - Overwriting Moved lin => re-establishes Owned
                        // - Overwriting Owned/MaybeMoved aff => drops old value first, sets Owned
                        if b.mode == Mode::Lin && b.state == BindingState::Owned {
                            self.diag(
                                "E_LIN_LEAK",
                                format!("cannot overwrite unconsumed linear variable `{}`", name),
                                span,
                                Some(lhs.id),
                            );
                        }
                        if let Some(val_r) = rhs_ty.region_bound() {
                            if val_r > b.region_id && val_r < 10000 {
                                self.diag(
                                    "E_REGION_ESCAPE",
                                    format!(
                                        "value bound to region {} cannot escape into outer variable `{}`",
                                        val_r, name
                                    ),
                                    span,
                                    Some(lhs.id),
                                );
                            }
                        }
                        if let Some(vm) = self.lookup_var_mut(name) {
                            vm.state = BindingState::Owned;
                            vm.moved_fields.clear();
                        }
                    } else if b.state != BindingState::Owned {
                        self.diag(
                            "E_USE_AFTER_MOVE",
                            format!("use of moved binding `{}`", name),
                            span,
                            Some(lhs.id),
                        );
                    }
                    self.unify_infer(&b.ty, rhs_ty);
                    if op == AssignOp::Assign {
                        self.check_types_compatible(&b.ty, rhs_ty, span, lhs.id);
                    } else {
                        let bin_op = match op {
                            AssignOp::AddAssign => BinOp::Add,
                            AssignOp::SubAssign => BinOp::Sub,
                            AssignOp::MulAssign => BinOp::Mul,
                            AssignOp::DivAssign => BinOp::Div,
                            AssignOp::Assign => unreachable!(),
                        };
                        let _ = self.check_binary_op_types(bin_op, &b.ty, rhs_ty, span, lhs.id);
                    }
                    let node_ty = self.resolve_infer(&b.ty);
                    self.record_node(lhs.id, node_ty.clone(), effect::MEM_WRITE);
                    (effect::MEM_WRITE, Some(node_ty))
                } else {
                    self.diag(
                        "E_UNRESOLVED",
                        format!("unresolved variable `{}`", name),
                        span,
                        Some(lhs.id),
                    );
                    (effect::MEM_WRITE, None)
                }
            }
            ExprKind::Index { target, indices } => {
                if let Some(root) = self.root_var_name(target) {
                    if let Some(b) = self.lookup_var(&root).cloned() {
                        if let Some(val_r) = rhs_ty.region_bound() {
                            if val_r > b.region_id && val_r < 10000 {
                                self.diag(
                                    "E_REGION_ESCAPE",
                                    format!(
                                        "value bound to region {} cannot escape into outer variable `{}`",
                                        val_r, root
                                    ),
                                    span,
                                    Some(lhs.id),
                                );
                            }
                        }
                        let target_bt = self.extract_borrow_target(target);
                        let tid = target_bt
                            .as_ref()
                            .map(|bt| bt.target_id)
                            .or_else(|| b.is_borrow_of.as_ref().map(|bt| bt.target_id))
                            .unwrap_or(b.decl_id);
                        let excl = self.borrow_excluded_ids_for_root(&root);
                        let fpath = target_bt
                            .as_ref()
                            .map(|bt| bt.field_path.clone())
                            .unwrap_or_else(|| self.extract_field_path(target));
                        let mut is_soa_assign = false;
                        if let ExprKind::FieldAccess {
                            target: tbl_target,
                            field,
                        } = &target.kind
                        {
                            let (tbl_ty_opt, _) = self.check_place_expr(tbl_target);
                            if self.resolve_soa_for_field(&tbl_ty_opt).is_some() {
                                is_soa_assign = true;
                                if let Some(reason) = self.place_immut_violation(target) {
                                    self.diag(
                                        "E_IMMUT_ASSIGN",
                                        format!(
                                            "cannot write column `{}.{}` through {}",
                                            root, field, reason
                                        ),
                                        span,
                                        Some(lhs.id),
                                    );
                                }
                                let active = self.active_borrows_of(tid);
                                if active.iter().any(|ab| {
                                    !excl.contains(&ab.borrower_id)
                                        && field_paths_overlap(&ab.field_path, &fpath)
                                }) {
                                    self.diag(
                                        "E_BORROW_ALIAS",
                                        format!(
                                            "cannot mutate `{}.{}` while it is borrowed",
                                            root, field
                                        ),
                                        span,
                                        Some(lhs.id),
                                    );
                                }
                            }
                        }
                        if !is_soa_assign {
                            let active = self.active_borrows_of(tid);
                            if active.iter().any(|ab| {
                                !excl.contains(&ab.borrower_id)
                                    && field_paths_overlap(&ab.field_path, &fpath)
                            }) {
                                self.diag(
                                    "E_BORROW_ALIAS",
                                    format!("cannot mutate `{}` while it is borrowed", root),
                                    span,
                                    Some(lhs.id),
                                );
                            }
                        }
                    }
                }
                let (t_ty, t_eff) = self.check_place_expr(target);
                let is_soa_col_assign = matches!(
                    &target.kind,
                    ExprKind::FieldAccess { target: tbl_target, .. }
                        if self.node_types.get(&tbl_target.id).is_some_and(|tt| self.resolve_soa_for_field(tt).is_some())
                );
                if !is_soa_col_assign {
                    if let Some(reason) = self.place_immut_violation(lhs) {
                        self.diag(
                            "E_IMMUT_ASSIGN",
                            format!("cannot assign indexed element through {}", reason),
                            span,
                            Some(lhs.id),
                        );
                    }
                }
                let mut eff = t_eff | effect::MEM_WRITE;
                for idx in indices {
                    let (_, i_eff) = self.check_expr(idx);
                    eff |= i_eff;
                }
                let raw_t_ty = self.resolve_infer(&t_ty);
                let is_opaque_packed = match &raw_t_ty {
                    HirType::Tensor { elem, .. } => {
                        matches!(elem.as_ref(), HirType::Trit2 | HirType::Bit1)
                    }
                    HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => matches!(
                        inner.as_ref(),
                        HirType::Tensor { elem, .. }
                            if matches!(elem.as_ref(), HirType::Trit2 | HirType::Bit1)
                    ),
                    _ => false,
                };
                if is_opaque_packed {
                    self.diag(
                        "E_TYPE_MISMATCH",
                        "cannot directly index opaque packed `tensor<t2>`/`tensor<b1>`; use `bitnet_*` kernels",
                        span,
                        Some(lhs.id),
                    );
                }
                let elem_ty = match raw_t_ty {
                    HirType::Slice { elem }
                    | HirType::RefSlice { elem, .. }
                    | HirType::Array { elem, .. } => *elem,
                    HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => match *inner {
                        HirType::Slice { elem }
                        | HirType::RefSlice { elem, .. }
                        | HirType::Array { elem, .. } => *elem,
                        HirType::Tensor { elem, .. } => *elem,
                        other => other,
                    },
                    HirType::Tensor { elem, .. } => *elem,
                    _ => rhs_ty.clone(),
                };
                self.unify_infer(&elem_ty, rhs_ty);
                if op == AssignOp::Assign {
                    self.check_types_compatible(&elem_ty, rhs_ty, span, lhs.id);
                } else {
                    let bin_op = match op {
                        AssignOp::AddAssign => BinOp::Add,
                        AssignOp::SubAssign => BinOp::Sub,
                        AssignOp::MulAssign => BinOp::Mul,
                        AssignOp::DivAssign => BinOp::Div,
                        AssignOp::Assign => unreachable!(),
                    };
                    let _ = self.check_binary_op_types(bin_op, &elem_ty, rhs_ty, span, lhs.id);
                }
                let elem_ty = self.resolve_infer(&elem_ty);
                self.record_node(lhs.id, elem_ty.clone(), eff);
                (eff, Some(elem_ty))
            }
            ExprKind::FieldAccess { target, field } => {
                if let Some(root) = self.root_var_name(target) {
                    if let Some(b) = self.lookup_var(&root).cloned() {
                        if let Some(val_r) = rhs_ty.region_bound() {
                            if val_r > b.region_id && val_r < 10000 {
                                self.diag(
                                    "E_REGION_ESCAPE",
                                    format!(
                                        "value bound to region {} cannot escape into outer variable `{}`",
                                        val_r, root
                                    ),
                                    span,
                                    Some(lhs.id),
                                );
                            }
                        }
                    }
                }
                let (t_ty, t_eff) = self.check_place_expr(target);
                if matches!(self.resolve_infer(&t_ty), HirType::Ref { .. } | HirType::Ptr { is_mut: false, .. }) {
                    self.diag(
                        "E_IMMUT_ASSIGN",
                        format!("cannot assign to field `{field}` through immutable reference"),
                        span,
                        Some(lhs.id),
                    );
                }
                let field_ty = if let Some((name, fields, _)) = self.resolve_soa_for_field(&t_ty) {
                    if field == "len" {
                        self.diag(
                            "E_IMMUT_ASSIGN",
                            format!("cannot assign to read-only length field `{name}.len`"),
                            span,
                            Some(lhs.id),
                        );
                        Some(HirType::UInt(64))
                    } else if fields.iter().any(|(n, _, _, _)| n == field) {
                        self.diag(
                            "E_IMMUT_ASSIGN",
                            format!(
                                "cannot overwrite soa table column `{name}.{field}` directly; assign elements via `{field}[i] = ...`"
                            ),
                            span,
                            Some(lhs.id),
                        );
                        None
                    } else {
                        self.diag(
                            "E_UNKNOWN_FIELD",
                            format!("no column `{field}` on soa table `{name}`"),
                            span,
                            Some(lhs.id),
                        );
                        None
                    }
                } else if field == "len" && self.resolve_slice_or_array_for_len(&t_ty) {
                    self.diag(
                        "E_IMMUT_ASSIGN",
                        "cannot assign to read-only length field `.len`",
                        span,
                        Some(lhs.id),
                    );
                    Some(HirType::UInt(64))
                } else if let Some((name, fields)) = self.resolve_struct_for_field(&t_ty) {
                    if let Some((_, ft, _)) = fields.iter().find(|(n, _, _)| n == field) {
                        Some(ft.clone())
                    } else {
                        self.diag(
                            "E_UNKNOWN_FIELD",
                            format!("no field `{field}` on struct `{name}`"),
                            span,
                            Some(lhs.id),
                        );
                        None
                    }
                } else {
                    None
                };
                if let Some(ft) = &field_ty {
                    self.unify_infer(ft, rhs_ty);
                    if op == AssignOp::Assign {
                        self.check_types_compatible(ft, rhs_ty, span, lhs.id);
                    }
                }
                let eff = t_eff | effect::MEM_WRITE;
                self.record_node(
                    lhs.id,
                    field_ty.clone().unwrap_or_else(|| rhs_ty.clone()),
                    eff,
                );
                (eff, field_ty)
            }
            ExprKind::Unary {
                op: UnaryOp::Deref,
                expr: inner,
            } => {
                if let Some(root) = self.root_var_name(inner) {
                    if let Some(b) = self.lookup_var(&root).cloned() {
                        if let Some(val_r) = rhs_ty.region_bound() {
                            if val_r > b.region_id && val_r < 10000 {
                                self.diag(
                                    "E_REGION_ESCAPE",
                                    format!(
                                        "value bound to region {} cannot escape into outer variable `{}`",
                                        val_r, root
                                    ),
                                    span,
                                    Some(lhs.id),
                                );
                            }
                        }
                    }
                }
                let (i_ty, i_eff) = self.check_place_expr(inner);
                if matches!(self.resolve_infer(&i_ty), HirType::Ref { .. } | HirType::Ptr { is_mut: false, .. }) {
                    self.diag(
                        "E_IMMUT_ASSIGN",
                        "cannot assign through dereference of immutable reference",
                        span,
                        Some(lhs.id),
                    );
                }
                let deref_target = match self.resolve_infer(&i_ty) {
                    HirType::Ref { inner, .. }
                    | HirType::MutRef { inner, .. }
                    | HirType::Ptr { inner, .. } => Some(*inner),
                    _ => None,
                };
                let eff = i_eff | effect::MEM_WRITE;
                self.record_node(
                    lhs.id,
                    deref_target.clone().unwrap_or_else(|| rhs_ty.clone()),
                    eff,
                );
                (eff, deref_target)
            }
            _ => {
                let (ty, eff) = self.check_expr_with_mode(lhs, false);
                self.record_node(lhs.id, ty.clone(), eff | effect::MEM_WRITE);
                (eff | effect::MEM_WRITE, Some(ty))
            }
        }
    }

    fn check_expr(&mut self, expr: &Expr) -> (HirType, u16) {
        self.check_expr_with_mode(expr, false)
    }

    /// Iteratively checks `if / else if / ... / else` chains so arbitrarily deep
    /// `else if` cascades execute in O(1) Rust call-stack depth (preventing debug-build
    /// stack overflows on multi-hundred-branch chains while preserving exact binding-state,
    /// borrow-target, drop-flag, and inference semantics).
    fn check_if_expr(&mut self, root_expr: &Expr, consume_if_var: bool) -> (HirType, u16) {
        let mut frames = Vec::new();
        let mut cur: &Expr = root_expr;
        let (mut cur_e_ty, mut cur_e_eff, mut cur_else_id, mut cur_has_else) = loop {
            let ExprKind::If {
                cond,
                then_block,
                else_branch,
            } = &cur.kind
            else {
                unreachable!("check_if_expr called on non-If expression");
            };
            let (c_ty, c_eff) = self.check_expr(cond);
            self.unify_infer(&c_ty, &HirType::Bool);
            let c_res = self.resolve_infer(&c_ty);
            if matches!(
                c_res,
                HirType::Int(_)
                    | HirType::UInt(_)
                    | HirType::Float(_)
                    | HirType::Str
                    | HirType::Char
                    | HirType::Unit
                    | HirType::Bit1
                    | HirType::Trit2
            ) {
                self.diag(
                    "E_TYPE_MISMATCH",
                    format!("`if` condition must be `Bool`, got `{c_res:?}` (use an explicit comparison like `!= 0`)"),
                    cond.span,
                    Some(cond.id),
                );
            }
            let pre = self.snapshot_binding_states();

            let (t_ty, t_eff) = self.check_block_with_consume(then_block, None, consume_if_var);
            let then_post = self.snapshot_binding_states();

            self.restore_binding_states(&pre);
            frames.push((cur, then_block, c_eff, t_ty, t_eff, pre, then_post));

            match else_branch {
                Some(ElseBranch::If(next_if)) => {
                    cur = next_if;
                }
                Some(ElseBranch::Block(b)) => {
                    let (e_ty, e_eff) = self.check_block_with_consume(b, None, consume_if_var);
                    break (e_ty, e_eff, Some(b.id), true);
                }
                None => {
                    break (HirType::Unit, effect::PURE, None, false);
                }
            }
        };

        let mut cur_else_post = self.snapshot_binding_states();
        let mut out = (HirType::Unit, effect::PURE);

        for (expr, then_block, c_eff, t_ty, t_eff, pre, then_post) in frames.into_iter().rev() {
            let t_div = matches!(t_ty, HirType::Never);
            let e_div = matches!(cur_e_ty, HirType::Never);
            let res_ty = match (t_div, e_div) {
                (true, true) => HirType::Never,
                (true, false) => {
                    self.restore_binding_states(&cur_else_post);
                    self.resolve_infer(&cur_e_ty)
                }
                (false, true) => {
                    self.restore_binding_states(&then_post);
                    self.resolve_infer(&t_ty)
                }
                (false, false) => {
                    let mut df_plans = Vec::new();
                    self.merge_two_branch_states(
                        &pre,
                        &then_post,
                        &cur_else_post,
                        expr.span,
                        expr.id,
                        &mut df_plans,
                    );
                    if !df_plans.is_empty() {
                        self.drop_flags.insert(expr.id, df_plans);
                    }
                    if cur_has_else {
                        self.unify_infer(&t_ty, &cur_e_ty);
                        self.check_types_compatible(&t_ty, &cur_e_ty, expr.span, expr.id);
                        self.resolve_infer(&t_ty)
                    } else {
                        HirType::Unit
                    }
                }
            };
            let eff = c_eff | t_eff | cur_e_eff;
            let mut if_bts = Vec::new();
            if let Some(tb) = self.expr_borrows.get(&then_block.id).cloned() {
                for bt in tb {
                    if !if_bts.contains(&bt) {
                        if_bts.push(bt);
                    }
                }
            }
            let mut if_eb = self.expr_elem_borrows.get(&then_block.id).cloned();
            let mut if_fb = self
                .expr_field_borrows
                .get(&then_block.id)
                .cloned()
                .unwrap_or_default();
            if let Some(else_id) = cur_else_id {
                if let Some(ebts) = self.expr_borrows.get(&else_id).cloned() {
                    for bt in ebts {
                        if !if_bts.contains(&bt) {
                            if_bts.push(bt);
                        }
                    }
                }
                if let Some(e_elem) = self.expr_elem_borrows.get(&else_id).cloned() {
                    match &mut if_eb {
                        Some(cur_eb) if cur_eb.len() == e_elem.len() => {
                            for (dst, src) in cur_eb.iter_mut().zip(e_elem.into_iter()) {
                                for bt in src {
                                    if !dst.contains(&bt) {
                                        dst.push(bt);
                                    }
                                }
                            }
                        }
                        None => if_eb = Some(e_elem),
                        _ => {}
                    }
                }
                if let Some(e_fb) = self.expr_field_borrows.get(&else_id).cloned() {
                    for (k, v) in e_fb {
                        let entry = if_fb.entry(k).or_default();
                        for bt in v {
                            if !entry.contains(&bt) {
                                entry.push(bt);
                            }
                        }
                    }
                }
            }
            if !if_bts.is_empty() {
                self.expr_borrows.insert(expr.id, if_bts);
            }
            if let Some(eb) = if_eb {
                self.expr_elem_borrows.insert(expr.id, eb);
            }
            if !if_fb.is_empty() {
                self.expr_field_borrows.insert(expr.id, if_fb);
            }
            self.record_node(expr.id, res_ty.clone(), eff);

            cur_else_post = self.snapshot_binding_states();
            cur_e_ty = res_ty.clone();
            cur_e_eff = eff;
            cur_else_id = Some(expr.id);
            cur_has_else = true;
            out = (res_ty, eff);
        }

        out
    }

    fn check_expr_with_mode(&mut self, expr: &Expr, consume_if_var: bool) -> (HirType, u16) {
        match &expr.kind {
            ExprKind::Literal(lit) => {
                let ty = match lit {
                    Literal::Int { value, suffix, raw } => {
                        if suffix.is_none() {
                            self.unsuffixed_int_lits.push((
                                expr.id,
                                *value,
                                raw.clone(),
                                false,
                                expr.span,
                            ));
                        }
                        self.validate_int_literal(
                            *value,
                            suffix.as_deref(),
                            raw,
                            false,
                            expr.span,
                            expr.id,
                        )
                    }
                    Literal::Float { suffix, raw, .. } => {
                        self.validate_float_literal(suffix.as_deref(), raw, expr.span, expr.id)
                    }
                    Literal::Str(_) => HirType::Str,
                    Literal::Char(_) => HirType::Char,
                    Literal::Bool(_) => HirType::Bool,
                };
                self.record_node(expr.id, ty.clone(), effect::PURE);
                (ty, effect::PURE)
            }
            ExprKind::Unit => {
                self.record_node(expr.id, HirType::Unit, effect::PURE);
                (HirType::Unit, effect::PURE)
            }
            ExprKind::Path(p) => {
                let name = p.as_joined();
                if let Some(b) = self.lookup_var(&name).cloned() {
                    if b.state != BindingState::Owned {
                        self.diag(
                            "E_USE_AFTER_MOVE",
                            format!("use of moved value `{}`", name),
                            expr.span,
                            Some(expr.id),
                        );
                    }
                    if consume_if_var && b.mode != Mode::Copy {
                        if !b.moved_fields.is_empty() {
                            self.diag(
                                "E_USE_AFTER_MOVE",
                                format!("cannot move `{}` after moving field(s) out of it", name),
                                expr.span,
                                Some(expr.id),
                            );
                        }
                        if !self.active_borrows_of(b.decl_id).is_empty() {
                            self.diag(
                                "E_BORROW_ALIAS",
                                format!("cannot move `{}` while an active borrow exists", name),
                                expr.span,
                                Some(expr.id),
                            );
                        }
                        if let Some(vm) = self.lookup_var_mut(&name) {
                            vm.state = BindingState::Moved;
                        }
                        self.add_linearity_flag(expr.id, linearity::CONSUMED_ON_EXIT);
                        self.overlay_edges.push(OverlayEdge {
                            src: b.decl_id,
                            dst: expr.id,
                            kind: OverlayEdgeKind::LinearConsume,
                            slot: None,
                        });
                    } else {
                        self.overlay_edges.push(OverlayEdge {
                            src: b.decl_id,
                            dst: expr.id,
                            kind: OverlayEdgeKind::Data,
                            slot: None,
                        });
                    }
                    let resolved_ty = self.resolve_infer(&b.ty);
                    self.record_node(expr.id, resolved_ty.clone(), effect::PURE);
                    (resolved_ty, effect::PURE)
                } else if let Some(ct) = self.consts.get(&name).cloned() {
                    self.record_node(expr.id, ct.clone(), effect::PURE);
                    (ct, effect::PURE)
                } else if let Some(fi) = self.fns.get(&name).cloned() {
                    let ty = HirType::Fn {
                        region: None,
                        mode: Mode::Copy,
                        params: fi.params.into_iter().map(|(_, t, _)| t).collect(),
                        ret: Box::new(fi.ret_type),
                    };
                    self.record_node(expr.id, ty.clone(), effect::PURE);
                    (ty, effect::PURE)
                } else if p.segments.len() == 2 {
                    if let Some((emode, variants)) = self.enums.get(&p.segments[0]).cloned() {
                        if variants.iter().any(|(vn, _)| vn == &p.segments[1]) {
                            let ty = HirType::Enum {
                                name: p.segments[0].clone(),
                                mode: emode,
                                variants,
                            };
                            self.record_node(expr.id, ty.clone(), effect::PURE);
                            return (ty, effect::PURE);
                        }
                        self.diag(
                            "E_UNBOUND_VAR",
                            format!("unknown enum variant `{}`", name),
                            expr.span,
                            Some(expr.id),
                        );
                        let ty = self.fresh_infer();
                        self.record_node(expr.id, ty.clone(), effect::PURE);
                        return (ty, effect::PURE);
                    }
                    self.diag(
                        "E_UNBOUND_VAR",
                        format!("unbound path `{}`", name),
                        expr.span,
                        Some(expr.id),
                    );
                    let ty = self.fresh_infer();
                    self.record_node(expr.id, ty.clone(), effect::PURE);
                    (ty, effect::PURE)
                } else {
                    self.diag(
                        "E_UNBOUND_VAR",
                        format!("unbound variable or path `{}`", name),
                        expr.span,
                        Some(expr.id),
                    );
                    let ty = self.fresh_infer();
                    self.record_node(expr.id, ty.clone(), effect::PURE);
                    (ty, effect::PURE)
                }
            }
            ExprKind::Tuple(elems) => {
                let mut ts = Vec::new();
                let mut eff = effect::PURE;
                for e in elems {
                    let (t, te) = self.check_expr_with_mode(e, true);
                    ts.push(t);
                    eff |= te;
                }
                let pairs: Vec<(&Expr, Span)> = elems.iter().map(|e| (e, e.span)).collect();
                self.check_expr_list_borrows(expr.id, &pairs, "tuple");
                let mut per_elem = Vec::with_capacity(elems.len());
                let mut all_bts = Vec::new();
                let mut any_elem_borrow = false;
                for e in elems {
                    let mut eb = Vec::new();
                    self.extract_all_borrow_targets(e, &mut eb);
                    if !eb.is_empty() {
                        any_elem_borrow = true;
                        for bt in &eb {
                            if !all_bts.contains(bt) {
                                all_bts.push(bt.clone());
                            }
                        }
                    }
                    per_elem.push(eb);
                }
                if any_elem_borrow {
                    self.expr_elem_borrows.insert(expr.id, per_elem);
                    self.expr_borrows.insert(expr.id, all_bts);
                }
                let ty = HirType::Tuple(ts);
                self.record_node(expr.id, ty.clone(), eff);
                (ty, eff)
            }
            ExprKind::Array(elems) => {
                let mut eff = effect::PURE;
                let mut elem_ty = None;
                for e in elems {
                    let (t, te) = self.check_expr_with_mode(e, true);
                    eff |= te;
                    if elem_ty.is_none() {
                        elem_ty = Some(t);
                    }
                }
                let pairs: Vec<(&Expr, Span)> = elems.iter().map(|e| (e, e.span)).collect();
                self.check_expr_list_borrows(expr.id, &pairs, "array");
                let mut all_bts = Vec::new();
                for e in elems {
                    self.extract_all_borrow_targets(e, &mut all_bts);
                }
                if !all_bts.is_empty() {
                    self.expr_borrows.insert(expr.id, all_bts);
                }
                let ty = HirType::Array {
                    elem: Box::new(elem_ty.unwrap_or_else(|| self.fresh_infer())),
                    len: Some(elems.len() as u64),
                };
                self.record_node(expr.id, ty.clone(), eff);
                (ty, eff)
            }
            ExprKind::Block(blk) => {
                let res = self.check_block_with_consume(blk, None, consume_if_var);
                if let Some(bts) = self.expr_borrows.get(&blk.id).cloned() {
                    self.expr_borrows.insert(expr.id, bts);
                }
                if let Some(eb) = self.expr_elem_borrows.get(&blk.id).cloned() {
                    self.expr_elem_borrows.insert(expr.id, eb);
                }
                if let Some(fb) = self.expr_field_borrows.get(&blk.id).cloned() {
                    self.expr_field_borrows.insert(expr.id, fb);
                }
                res
            }
            ExprKind::Region {
                name,
                name_span,
                body,
            } => {
                let rid = self.regions.len() as RegionId;
                let parent = self.current_region();
                self.regions.push(HirRegion {
                    id: rid,
                    name: name.clone(),
                    parent: Some(parent),
                    span: *name_span,
                });
                let prev_named = self.named_regions.insert(name.clone(), rid);
                self.active_region_stack.push(rid);
                self.push_scope(ScopeKind::Region(rid), rid);

                let (ty, b_eff) = self.check_block_with_consume(body, None, consume_if_var);

                let exit = self.pop_scope(body.span);
                self.scope_exits.insert(expr.id, exit);
                self.active_region_stack.pop();
                if let Some(old) = prev_named {
                    self.named_regions.insert(name.clone(), old);
                } else {
                    self.named_regions.remove(name);
                }

                // Region escape check: returned value cannot carry @rid
                if ty.region_bound() == Some(rid) {
                    self.diag(
                        "E_REGION_ESCAPE",
                        format!("reference bound to region `{}` escapes region scope", name),
                        expr.span,
                        Some(expr.id),
                    );
                }

                if let Some(bts) = self.expr_borrows.get(&body.id).cloned() {
                    self.expr_borrows.insert(expr.id, bts);
                }
                if let Some(eb) = self.expr_elem_borrows.get(&body.id).cloned() {
                    self.expr_elem_borrows.insert(expr.id, eb);
                }
                if let Some(fb) = self.expr_field_borrows.get(&body.id).cloned() {
                    self.expr_field_borrows.insert(expr.id, fb);
                }

                let eff = b_eff | effect::REGION_ALLOC;
                self.record_node(expr.id, ty.clone(), eff);
                self.node_regions.insert(expr.id, rid);
                (ty, eff)
            }
            ExprKind::Alloc {
                ty,
                size,
                in_region,
            } => {
                let elem_ty = self.resolve_type_expr(ty, &HashMap::new(), &HashMap::new());
                if elem_ty.mode() == Mode::Lin {
                    self.diag(
                        "E_LIN_IN_REGION_ALLOC",
                        "cannot allocate linear type inside a region slab arena",
                        expr.span,
                        Some(expr.id),
                    );
                }
                if self.in_qkernel {
                    self.diag(
                        "E_HIDDEN_ALLOC",
                        "region allocation is not allowed inside qkernel",
                        expr.span,
                        Some(expr.id),
                    );
                }
                let (_, s_eff) = self.check_expr(size);
                let rid = if let Some(rname) = in_region {
                    if let Some(&r) = self.named_regions.get(rname) {
                        r
                    } else {
                        self.diag(
                            "E_NO_ACTIVE_REGION",
                            format!("region `{}` is not active in scope", rname),
                            expr.span,
                            Some(expr.id),
                        );
                        0
                    }
                } else {
                    let cur = self.current_region();
                    if cur == 0 {
                        self.diag(
                            "E_NO_ACTIVE_REGION",
                            "alloc requires an active lexical region",
                            expr.span,
                            Some(expr.id),
                        );
                    }
                    cur
                };
                let res_ty = HirType::MutRef {
                    region: Some(rid),
                    inner: Box::new(HirType::Slice {
                        elem: Box::new(elem_ty),
                    }),
                };
                let eff = s_eff | effect::REGION_ALLOC;
                self.record_node(expr.id, res_ty.clone(), eff);
                self.node_regions.insert(expr.id, rid);
                (res_ty, eff)
            }
            ExprKind::QRegNew { dim } => {
                let (d, dn) = match dim {
                    ConstDim::Int {
                        value,
                        suffix,
                        raw,
                        span,
                    } => {
                        let _ = self.validate_int_literal(
                            *value,
                            suffix.as_deref(),
                            raw,
                            false,
                            *span,
                            expr.id,
                        );
                        (Some(*value), None)
                    }
                    ConstDim::Ident { name, .. } => (None, Some(name.clone())),
                    ConstDim::Expr(e) => {
                        self.check_expr(e);
                        (None, None)
                    }
                };
                let ty = HirType::QReg { dim: d, dim_name: dn };
                self.record_node(expr.id, ty.clone(), effect::PURE);
                (ty, effect::PURE)
            }
            ExprKind::TensorNew { elem_ty, dims, args } => {
                let et = self.resolve_type_expr(elem_ty, &HashMap::new(), &HashMap::new());
                let mut eff = effect::REGION_ALLOC;
                for d in dims {
                    let (_, de) = self.check_expr(d);
                    eff |= de;
                }
                for a in args {
                    let (_, ae) = self.check_expr(&a.value);
                    eff |= ae;
                }
                let reg = if self.current_region() > 0 {
                    Some(self.current_region())
                } else {
                    None
                };
                let ty = HirType::Tensor {
                    elem: Box::new(et),
                    rank: dims.len(),
                    region: reg,
                };
                self.record_node(expr.id, ty.clone(), eff);
                (ty, eff)
            }
            ExprKind::MpsNew {
                elem_ty,
                length,
                chi,
                args,
            } => {
                let et = self.resolve_type_expr(elem_ty, &HashMap::new(), &HashMap::new());
                let (_, le) = self.check_expr(length);
                let (_, ce) = self.check_expr(chi);
                let mut eff = effect::REGION_ALLOC | le | ce;
                for a in args {
                    let (_, ae) = self.check_expr(&a.value);
                    eff |= ae;
                }
                let ty = HirType::Mps { elem: Box::new(et) };
                self.record_node(expr.id, ty.clone(), eff);
                (ty, eff)
            }
            ExprKind::TensorContract { terms, out_indices } => {
                let mut elem = HirType::Float(64);
                for term in terms {
                    if let Some(b) = self.lookup_var(&term.tensor).cloned() {
                        if b.state != BindingState::Owned {
                            self.diag(
                                "E_USE_AFTER_MOVE",
                                format!("use of moved tensor `{}` in contract", term.tensor),
                                term.span,
                                Some(term.id),
                            );
                        }
                        if let HirType::Tensor { elem: e, .. }
                        | HirType::Ref { inner: e, .. }
                        | HirType::MutRef { inner: e, .. } = &b.ty
                        {
                            if let HirType::Tensor { elem: inner_e, .. } = e.as_ref() {
                                elem = (**inner_e).clone();
                            } else {
                                elem = (**e).clone();
                            }
                        }
                        self.overlay_edges.push(OverlayEdge {
                            src: b.decl_id,
                            dst: term.id,
                            kind: OverlayEdgeKind::TensorContract,
                            slot: None,
                        });
                    }
                    self.record_node(term.id, HirType::Unit, effect::MEM_READ);
                }
                let reg = if self.current_region() > 0 {
                    Some(self.current_region())
                } else {
                    None
                };
                let ty = HirType::Tensor {
                    elem: Box::new(elem),
                    rank: out_indices.len(),
                    region: reg,
                };
                let eff = effect::MEM_READ | effect::REGION_ALLOC;
                self.record_node(expr.id, ty.clone(), eff);
                (ty, eff)
            }
            ExprKind::Unary { op, expr: inner } => {
                match op {
                    UnaryOp::Ref => {
                        let (inner_ty, inner_eff) = self.check_place_expr(inner);
                        if inner_ty.is_quantum() {
                            self.diag(
                                "E_QUANTUM_SHARED_BORROW",
                                "shared immutable borrow `&` of quantum state is forbidden",
                                expr.span,
                                Some(expr.id),
                            );
                        }
                        let cur_path = self.extract_field_path(inner);
                        let target_info = self
                            .extract_borrow_target(inner)
                            .and_then(|bt| {
                                self.root_var_name(inner)
                                    .map(|r| (bt.target_id, r))
                                    .or_else(|| Some((bt.target_id, "<borrowed>".to_string())))
                            })
                            .or_else(|| {
                                self.root_var_name(inner).and_then(|r| {
                                    self.lookup_var(&r).map(|b| (b.decl_id, r))
                                })
                            });
                        if let Some((tid, root_label)) = target_info {
                            let excl = self
                                .root_var_name(inner)
                                .map(|r| self.borrow_excluded_ids_for_root(&r))
                                .unwrap_or_default();
                            let active = self.active_borrows_of(tid);
                            if active.iter().any(|ab| {
                                !excl.contains(&ab.borrower_id)
                                    && ab.is_mut
                                    && field_paths_overlap(&ab.field_path, &cur_path)
                            }) {
                                self.diag(
                                    "E_BORROW_ALIAS",
                                    format!(
                                        "cannot create shared borrow of `{}` while mutable borrow is active",
                                        root_label
                                    ),
                                    expr.span,
                                    Some(expr.id),
                                );
                            }
                        }
                        let rid = inner_ty.region_bound().or_else(|| {
                            self.root_var_name(inner).and_then(|r| {
                                self.lookup_var(&r).and_then(|b| {
                                    b.ty.region_bound().or(b.val_region).or(Some(b.region_id))
                                })
                            })
                        });
                        let res = HirType::Ref {
                            region: rid,
                            inner: Box::new(inner_ty),
                        };
                        self.add_linearity_flag(expr.id, linearity::BORROW_SHARED);
                        self.record_node(expr.id, res.clone(), inner_eff);
                        (res, inner_eff)
                    }
                    UnaryOp::RefMut => {
                        let (inner_ty, inner_eff) = self.check_place_expr(inner);
                        if let ExprKind::FieldAccess { target, field } = &inner.kind {
                            if field == "len" {
                                if let Some(tty) = self.node_types.get(&target.id).cloned() {
                                    if self.resolve_soa_for_field(&tty).is_some()
                                        || self.resolve_slice_or_array_for_len(&tty)
                                    {
                                        self.diag(
                                            "E_IMMUT_BORROW",
                                            "cannot mutably borrow read-only length field `.len`",
                                            expr.span,
                                            Some(expr.id),
                                        );
                                    }
                                }
                            }
                        }
                        let cur_path = self.extract_field_path(inner);
                        let is_direct_var_refmut = matches!(&inner.kind, ExprKind::Path(p) if p.segments.len() == 1);
                        if !is_direct_var_refmut {
                            if let Some(reason) = self.place_immut_violation(inner) {
                                self.diag(
                                    "E_IMMUT_BORROW",
                                    format!("cannot mutably borrow through {}", reason),
                                    expr.span,
                                    Some(expr.id),
                                );
                            }
                        }
                        if let Some(root) = self.root_var_name(inner) {
                            if let Some(b) = self.lookup_var(&root).cloned() {
                                if is_direct_var_refmut
                                    && !b.is_mut
                                    && !matches!(b.ty, HirType::MutRef { .. })
                                {
                                    self.diag(
                                        "E_IMMUT_BORROW",
                                        format!("cannot mutably borrow immutable binding `{}`", root),
                                        expr.span,
                                        Some(expr.id),
                                    );
                                }
                                let tid = self
                                    .extract_borrow_target(inner)
                                    .map(|bt| bt.target_id)
                                    .unwrap_or(b.decl_id);
                                let excl = self.borrow_excluded_ids_for_root(&root);
                                let active = self.active_borrows_of(tid);
                                if active.iter().any(|ab| {
                                    !excl.contains(&ab.borrower_id)
                                        && field_paths_overlap(&ab.field_path, &cur_path)
                                }) {
                                    self.diag(
                                        "E_BORROW_ALIAS",
                                        format!(
                                            "cannot mutably borrow `{}` while another overlapping borrow is active",
                                            root
                                        ),
                                        expr.span,
                                        Some(expr.id),
                                    );
                                }
                            }
                        }
                        let rid = inner_ty.region_bound().or_else(|| {
                            self.root_var_name(inner).and_then(|r| {
                                self.lookup_var(&r).and_then(|b| {
                                    b.ty.region_bound().or(b.val_region).or(Some(b.region_id))
                                })
                            })
                        });
                        let res = HirType::MutRef {
                            region: rid,
                            inner: Box::new(inner_ty),
                        };
                        self.add_linearity_flag(expr.id, linearity::BORROW_MUT);
                        self.record_node(expr.id, res.clone(), inner_eff);
                        (res, inner_eff)
                    }
                    UnaryOp::Deref => {
                        let (inner_ty, inner_eff) = self.check_expr_with_mode(inner, false);
                        let ri = self.resolve_infer(&inner_ty);
                        let res = match ri {
                            HirType::Ref { inner, .. }
                            | HirType::MutRef { inner, .. }
                            | HirType::Ptr { inner, .. } => *inner,
                            HirType::Infer(_) | HirType::Never | HirType::TypeParam { .. } => ri,
                            other => {
                                self.diag(
                                    "E_DEREF_NON_PTR",
                                    format!("cannot dereference non-pointer type `{:?}`", other),
                                    expr.span,
                                    Some(expr.id),
                                );
                                other
                            }
                        };
                        self.record_node(expr.id, res.clone(), inner_eff | effect::MEM_READ);
                        (res, inner_eff | effect::MEM_READ)
                    }
                    UnaryOp::Not => {
                        let (inner_ty, inner_eff) = self.check_expr_with_mode(inner, false);
                        self.record_node(expr.id, inner_ty.clone(), inner_eff);
                        (inner_ty, inner_eff)
                    }
                    UnaryOp::Neg => {
                        if let ExprKind::Literal(Literal::Int { value, suffix, raw }) = &inner.kind
                        {
                            if suffix.is_none() {
                                self.unsuffixed_int_lits.push((
                                    expr.id,
                                    *value,
                                    raw.clone(),
                                    true,
                                    expr.span,
                                ));
                            }
                            let inner_ty = self.validate_int_literal(
                                *value,
                                suffix.as_deref(),
                                raw,
                                true,
                                expr.span,
                                expr.id,
                            );
                            self.record_node(inner.id, inner_ty.clone(), effect::PURE);
                            self.record_node(expr.id, inner_ty.clone(), effect::PURE);
                            (inner_ty, effect::PURE)
                        } else {
                            let (inner_ty, inner_eff) = self.check_expr_with_mode(inner, false);
                            let ri = self.resolve_infer(&inner_ty);
                            if !matches!(
                                ri,
                                HirType::Int(_)
                                    | HirType::UInt(_)
                                    | HirType::Float(_)
                                    | HirType::Tensor { .. }
                                    | HirType::Infer(_)
                                    | HirType::Never
                                    | HirType::TypeParam { .. }
                                    | HirType::Named(_)
                            ) {
                                self.diag(
                                    "E_TYPE_MISMATCH",
                                    format!("unary `-` requires numeric operand, got `{:?}`", ri),
                                    expr.span,
                                    Some(expr.id),
                                );
                            }
                            self.record_node(expr.id, inner_ty.clone(), inner_eff);
                            (inner_ty, inner_eff)
                        }
                    }
                }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                // Binary operators borrow operands (including tensor `@`), never move `aff`/`lin`.
                let (lty, leff) = self.check_expr_with_mode(lhs, false);
                let (rty, reff) = self.check_expr_with_mode(rhs, false);
                if matches!(
                    op,
                    BinOp::Add
                        | BinOp::Sub
                        | BinOp::Mul
                        | BinOp::Div
                        | BinOp::Rem
                        | BinOp::BitAnd
                        | BinOp::BitOr
                        | BinOp::BitXor
                        | BinOp::Eq
                        | BinOp::Neq
                        | BinOp::Lt
                        | BinOp::Le
                        | BinOp::Gt
                        | BinOp::Ge
                ) {
                    let l_unsuf = Self::is_pure_unsuffixed_int_expr(lhs);
                    let r_unsuf = Self::is_pure_unsuffixed_int_expr(rhs);
                    if !l_unsuf && r_unsuf {
                        self.check_contextual_int_literals(rhs, &lty);
                    } else if l_unsuf && !r_unsuf {
                        self.check_contextual_int_literals(lhs, &rty);
                    } else if l_unsuf
                        && r_unsuf
                        && matches!(
                            op,
                            BinOp::Eq
                                | BinOp::Neq
                                | BinOp::Lt
                                | BinOp::Le
                                | BinOp::Gt
                                | BinOp::Ge
                        )
                    {
                        self.check_contextual_int_literals(lhs, &HirType::Int(64));
                        self.check_contextual_int_literals(rhs, &HirType::Int(64));
                    }
                } else if matches!(op, BinOp::Shl | BinOp::Shr)
                    && Self::is_pure_unsuffixed_int_expr(rhs)
                {
                    self.check_contextual_int_literals(rhs, &rty);
                }
                let mut eff = leff | reff;
                if *op == BinOp::MatMul {
                    eff |= effect::MEM_READ | effect::REGION_ALLOC;
                }
                let res = self.check_binary_op_types(*op, &lty, &rty, expr.span, expr.id);
                self.record_node(expr.id, res.clone(), eff);
                (res, eff)
            }
            ExprKind::Range {
                inclusive,
                start,
                end,
            } => {
                let (sty, se) = self.check_expr(start);
                let (ety, ee) = self.check_expr(end);
                let resolve_alias = |t: &HirType| -> HirType {
                    let mut cur = self.resolve_infer(t);
                    for _ in 0..16 {
                        if let HirType::Named(ref name) = cur {
                            if let Some(alias) = self.type_aliases.get(name) {
                                cur = self.resolve_infer(alias);
                                continue;
                            }
                        }
                        break;
                    }
                    cur
                };
                let rs = resolve_alias(&sty);
                let re = resolve_alias(&ety);

                let int_spec = |t: &HirType| -> Option<(bool, u16)> {
                    match t {
                        HirType::Int(b) => Some((true, *b)),
                        HirType::UInt(b) => Some((false, *b)),
                        _ => None,
                    }
                };
                let unsuffixed_int_val = |e: &Expr| -> Option<i128> {
                    match &e.kind {
                        ExprKind::Literal(Literal::Int {
                            value,
                            suffix: None,
                            ..
                        }) => Some(i128::from(*value)),
                        ExprKind::Unary {
                            op: UnaryOp::Neg,
                            expr: inner,
                        } => match &inner.kind {
                            ExprKind::Literal(Literal::Int {
                                value,
                                suffix: None,
                                ..
                            }) => Some(-i128::from(*value)),
                            _ => None,
                        },
                        _ => None,
                    }
                };
                let fits_int_spec = |val: i128, signed: bool, bits: u16| -> bool {
                    if bits == 0 || bits > 128 {
                        return false;
                    }
                    if signed {
                        if bits == 128 {
                            true
                        } else {
                            let min = -(1i128 << (bits - 1));
                            let max = (1i128 << (bits - 1)) - 1;
                            val >= min && val <= max
                        }
                    } else if bits >= 128 {
                        val >= 0
                    } else {
                        let max = (1i128 << bits) - 1;
                        val >= 0 && val <= max
                    }
                };
                let is_unresolved = |t: &HirType| {
                    matches!(
                        t,
                        HirType::Infer(_)
                            | HirType::Never
                            | HirType::TypeParam { .. }
                            | HirType::Named(_)
                    )
                };

                let elem_ty = match (int_spec(&rs), int_spec(&re)) {
                    (Some((ss, sb)), Some((es, eb))) => {
                        let s_lit = unsuffixed_int_val(start);
                        let e_lit = unsuffixed_int_val(end);
                        match (s_lit, e_lit) {
                            (Some(_), Some(_)) => {
                                self.check_contextual_int_literals(start, &rs);
                                self.check_contextual_int_literals(end, &rs);
                                rs.clone()
                            }
                            (Some(sv), None) => {
                                if !fits_int_spec(sv, es, eb) {
                                    self.diag(
                                        "E_TYPE_MISMATCH",
                                        format!(
                                            "range start literal `{sv}` does not fit in endpoint type `{re:?}`"
                                        ),
                                        start.span,
                                        Some(start.id),
                                    );
                                } else {
                                    self.check_contextual_int_literals(start, &re);
                                }
                                re.clone()
                            }
                            (None, Some(ev)) => {
                                if !fits_int_spec(ev, ss, sb) {
                                    self.diag(
                                        "E_TYPE_MISMATCH",
                                        format!(
                                            "range end literal `{ev}` does not fit in endpoint type `{rs:?}`"
                                        ),
                                        end.span,
                                        Some(end.id),
                                    );
                                } else {
                                    self.check_contextual_int_literals(end, &rs);
                                }
                                rs.clone()
                            }
                            (None, None) => {
                                if sb != eb || ss != es {
                                    self.diag(
                                        "E_TYPE_MISMATCH",
                                        format!(
                                            "range endpoints have mismatched integer types: `{rs:?}` vs `{re:?}`"
                                        ),
                                        expr.span,
                                        Some(expr.id),
                                    );
                                }
                                rs.clone()
                            }
                        }
                    }
                    (Some(_), None) if is_unresolved(&re) => rs.clone(),
                    (None, Some(_)) if is_unresolved(&rs) => re.clone(),
                    (None, None) if is_unresolved(&rs) && is_unresolved(&re) => rs.clone(),
                    _ => {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!(
                                "range endpoints must be integers of matching width, got `{rs:?}` and `{re:?}`"
                            ),
                            expr.span,
                            Some(expr.id),
                        );
                        rs.clone()
                    }
                };
                let res = HirType::Range {
                    elem: Box::new(elem_ty),
                    inclusive: *inclusive,
                };
                let eff = se | ee;
                self.record_node(expr.id, res.clone(), eff);
                (res, eff)
            }
            ExprKind::Cast { expr: inner, ty } => {
                let (_, eff) = self.check_expr(inner);
                let target_ty = self.resolve_cast_type(ty);
                if target_ty == HirType::Int(64) {
                    self.check_contextual_int_literals(inner, &HirType::Int(64));
                } else if target_ty == HirType::UInt(64)
                    && Self::is_pure_unsuffixed_int_expr(inner)
                    && !Self::is_direct_negated_unsuffixed_int(inner)
                {
                    self.check_contextual_int_literals(inner, &HirType::UInt(64));
                }
                self.record_node(expr.id, target_ty.clone(), eff);
                (target_ty, eff)
            }
            ExprKind::FieldAccess { target, field } => {
                let (tty, teff) = self.check_expr_with_mode(target, false);
                let mut is_soa_col = false;
                let res = if let Some((name, fields, soa_reg)) = self.resolve_soa_for_field(&tty) {
                    if field == "len" {
                        HirType::UInt(64)
                    } else if let Some((_, t, _, _)) = fields.iter().find(|(n, _, _, _)| n == field) {
                        is_soa_col = true;
                        let rid = soa_reg.or_else(|| tty.region_bound()).or_else(|| {
                            self.root_var_name(target).and_then(|r| {
                                self.lookup_var(&r).and_then(|b| {
                                    b.ty.region_bound().or(b.val_region).or(Some(b.region_id))
                                })
                            })
                        });
                        let tid = self
                            .extract_borrow_target(target)
                            .map(|bt| bt.target_id)
                            .or_else(|| {
                                self.root_var_name(target)
                                    .and_then(|r| self.lookup_var(&r).map(|b| b.decl_id))
                            });
                        if let Some(target_id) = tid {
                            let excl = self
                                .root_var_name(target)
                                .map(|r| self.borrow_excluded_ids_for_root(&r))
                                .unwrap_or_default();
                            let fpath = self.extract_field_path(expr);
                            let active = self.active_borrows_of(target_id);
                            if active.iter().any(|ab| {
                                !excl.contains(&ab.borrower_id)
                                    && ab.is_mut
                                    && field_paths_overlap(&ab.field_path, &fpath)
                            }) {
                                self.diag(
                                    "E_BORROW_ALIAS",
                                    format!(
                                        "cannot read column `{}.{}` while it is mutably borrowed",
                                        name, field
                                    ),
                                    expr.span,
                                    Some(expr.id),
                                );
                            }
                        }
                        HirType::RefSlice {
                            elem: Box::new(t.clone()),
                            region: rid,
                            table_id: tid,
                            col: field.clone(),
                            is_mut: false,
                        }
                    } else {
                        self.diag(
                            "E_UNKNOWN_FIELD",
                            format!("no column `{field}` on soa table `{name}`"),
                            expr.span,
                            Some(expr.id),
                        );
                        self.fresh_infer()
                    }
                } else if field == "len" && self.resolve_slice_or_array_for_len(&tty) {
                    HirType::UInt(64)
                } else if let Some((name, fields)) = self.resolve_struct_for_field(&tty) {
                    if let Some((_, t, _)) = fields.iter().find(|(n, _, _)| n == field) {
                        t.clone()
                    } else {
                        self.diag(
                            "E_UNKNOWN_FIELD",
                            format!("no field `{field}` on struct `{name}`"),
                            expr.span,
                            Some(expr.id),
                        );
                        self.fresh_infer()
                    }
                } else {
                    self.fresh_infer()
                };
                if !is_soa_col && res.mode() != Mode::Copy {
                    if let Some(root) = self.root_var_name(target) {
                        if matches!(tty, HirType::Ref { .. } | HirType::MutRef { .. }) {
                            if consume_if_var || res.mode() == Mode::Lin {
                                self.diag(
                                    "E_USE_AFTER_MOVE",
                                    format!(
                                        "cannot move non-Copy field `{}.{}` out of a reference",
                                        root, field
                                    ),
                                    expr.span,
                                    Some(expr.id),
                                );
                            }
                        } else if let Some(b) = self.lookup_var(&root).cloned() {
                            if b.moved_fields.contains(field) {
                                self.diag(
                                    if res.is_quantum() {
                                        "E_QUANTUM_CLONE"
                                    } else {
                                        "E_USE_AFTER_MOVE"
                                    },
                                    format!("field `{}.{}` was already moved", root, field),
                                    expr.span,
                                    Some(expr.id),
                                );
                            } else if consume_if_var {
                                if let Some(vm) = self.lookup_var_mut(&root) {
                                    vm.moved_fields.insert(field.clone());
                                }
                            }
                        }
                    }
                }
                self.record_node(expr.id, res.clone(), teff | effect::MEM_READ);
                (res, teff | effect::MEM_READ)
            }
            ExprKind::Index { target, indices } => {
                let (tty, mut eff) = self.check_expr_with_mode(target, false);
                if let ExprKind::FieldAccess {
                    target: tbl_target,
                    field,
                } = &target.kind
                {
                    if field != "len" {
                        if let Some(tbl_ty) = self.node_types.get(&tbl_target.id).cloned() {
                            if self.resolve_soa_for_field(&tbl_ty).is_some() {
                                if let Some(root) = self.root_var_name(target) {
                                    if let Some(b) = self.lookup_var(&root).cloned() {
                                        let tid = b
                                            .is_borrow_of
                                            .as_ref()
                                            .map(|bt| bt.target_id)
                                            .unwrap_or(b.decl_id);
                                        let excl = self.borrow_excluded_ids_for_root(&root);
                                        let fpath = self.extract_field_path(target);
                                        let active = self.active_borrows_of(tid);
                                        if active.iter().any(|ab| {
                                            !excl.contains(&ab.borrower_id)
                                                && ab.is_mut
                                                && field_paths_overlap(&ab.field_path, &fpath)
                                        }) {
                                            self.diag(
                                                "E_BORROW_ALIAS",
                                                format!(
                                                    "cannot read `{}.{}` while it is mutably borrowed",
                                                    root, field
                                                ),
                                                expr.span,
                                                Some(expr.id),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for idx in indices {
                    let (_, ie) = self.check_expr(idx);
                    eff |= ie;
                }
                let rtty = self.resolve_infer(&tty);
                let is_opaque_packed = match &rtty {
                    HirType::Tensor { elem, .. } => {
                        matches!(elem.as_ref(), HirType::Trit2 | HirType::Bit1)
                    }
                    HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => matches!(
                        inner.as_ref(),
                        HirType::Tensor { elem, .. }
                            if matches!(elem.as_ref(), HirType::Trit2 | HirType::Bit1)
                    ),
                    _ => false,
                };
                if is_opaque_packed {
                    self.diag(
                        "E_TYPE_MISMATCH",
                        "cannot directly index opaque packed `tensor<t2>`/`tensor<b1>`; use `bitnet_*` kernels",
                        expr.span,
                        Some(expr.id),
                    );
                }
                let is_range_subslice = indices.len() == 1
                    && matches!(&indices[0].kind, ExprKind::Range { .. });
                let res = if is_range_subslice {
                    match rtty {
                        HirType::Slice { elem }
                        | HirType::RefSlice { elem, .. }
                        | HirType::Array { elem, .. } => HirType::Slice { elem },
                        HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => {
                            match *inner {
                                HirType::Slice { elem }
                                | HirType::RefSlice { elem, .. }
                                | HirType::Array { elem, .. } => HirType::Slice { elem },
                                other => {
                                    self.diag(
                                        "E_TYPE_MISMATCH",
                                        format!("cannot range-slice non-slice/array type `{:?}`", other),
                                        expr.span,
                                        Some(expr.id),
                                    );
                                    other
                                }
                            }
                        }
                        HirType::Infer(_) | HirType::Never | HirType::TypeParam { .. } => {
                            self.fresh_infer()
                        }
                        other => {
                            self.diag(
                                "E_TYPE_MISMATCH",
                                format!("cannot range-slice non-slice/array type `{:?}`", other),
                                expr.span,
                                Some(expr.id),
                            );
                            other
                        }
                    }
                } else {
                    match rtty {
                        HirType::QReg { .. } => HirType::QBit,
                        HirType::Slice { elem }
                        | HirType::RefSlice { elem, .. }
                        | HirType::Array { elem, .. } => *elem,
                        HirType::Tensor { elem, .. } => *elem,
                        HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => match *inner {
                            HirType::Slice { elem }
                            | HirType::RefSlice { elem, .. }
                            | HirType::Array { elem, .. } => *elem,
                            HirType::Tensor { elem, .. } => *elem,
                            HirType::QReg { .. } => HirType::QBit,
                            other => other,
                        },
                        _ => self.fresh_infer(),
                    }
                };
                if res.mode() == Mode::Lin {
                    self.diag(
                        if res.is_quantum() {
                            "E_QUANTUM_CLONE"
                        } else {
                            "E_USE_AFTER_MOVE"
                        },
                        "cannot move linear element out via indexing; use `&mut q[i]` or `split_at`",
                        expr.span,
                        Some(expr.id),
                    );
                } else if res.mode() == Mode::Aff && consume_if_var {
                    self.diag(
                        "E_USE_AFTER_MOVE",
                        "cannot move affine element out of indexed array or slice; use `&` borrow or `dup`",
                        expr.span,
                        Some(expr.id),
                    );
                }
                self.record_node(expr.id, res.clone(), eff | effect::MEM_READ);
                (res, eff | effect::MEM_READ)
            }
            ExprKind::Call {
                callee,
                args,
                in_region,
            } => self.check_call(expr.id, expr.span, callee, args, in_region.as_deref()),
            ExprKind::If { .. } => self.check_if_expr(expr, consume_if_var),
            ExprKind::Match { scrutinee, arms } => {
                let (s_ty, mut eff) = self.check_expr_with_mode(scrutinee, true);
                let scrut_borrow = self.extract_borrow_target(scrutinee);
                let pre = self.snapshot_binding_states();
                let mut non_div_posts = Vec::new();
                let mut res_ty = None;
                let mut match_bts: Vec<BorrowTarget> = Vec::new();
                let mut match_eb: Option<Vec<Vec<BorrowTarget>>> = None;
                let mut match_fb: HashMap<String, Vec<BorrowTarget>> = HashMap::new();

                for arm in arms {
                    self.restore_binding_states(&pre);
                    self.push_scope(ScopeKind::Block, self.current_region());
                    self.bind_pattern_with_init(
                        &arm.pattern,
                        &s_ty,
                        false,
                        s_ty.region_bound(),
                        scrut_borrow.clone(),
                        Some(scrutinee),
                    );
                    let (aty, aeff) = self.check_expr_with_mode(&arm.body, true);
                    let mut arm_bts = Vec::new();
                    self.extract_all_borrow_targets(&arm.body, &mut arm_bts);
                    if !arm_bts.is_empty() {
                        for bt in &arm_bts {
                            if !match_bts.contains(bt) {
                                match_bts.push(bt.clone());
                            }
                        }
                        self.expr_borrows.insert(arm.id, arm_bts);
                    }
                    if let Some(eb) = self.lookup_expr_elem_borrows(&arm.body) {
                        self.expr_elem_borrows.insert(arm.id, eb.clone());
                        match &mut match_eb {
                            Some(cur) if cur.len() == eb.len() => {
                                for (dst, src) in cur.iter_mut().zip(eb.into_iter()) {
                                    for bt in src {
                                        if !dst.contains(&bt) {
                                            dst.push(bt);
                                        }
                                    }
                                }
                            }
                            None => match_eb = Some(eb),
                            _ => {}
                        }
                    }
                    if let Some(fb) = self.lookup_expr_field_borrows(&arm.body) {
                        self.expr_field_borrows.insert(arm.id, fb.clone());
                        for (k, v) in fb {
                            let entry = match_fb.entry(k).or_default();
                            for bt in v {
                                if !entry.contains(&bt) {
                                    entry.push(bt);
                                }
                            }
                        }
                    }
                    let exit = self.pop_scope(arm.span);
                    self.scope_exits.insert(arm.id, exit);
                    self.record_node(arm.id, aty.clone(), aeff);
                    eff |= aeff;
                    if !matches!(aty, HirType::Never) {
                        if let Some(ref first_ty) = res_ty {
                            self.unify_infer(first_ty, &aty);
                            self.check_types_compatible(first_ty, &aty, arm.span, arm.id);
                        } else {
                            res_ty = Some(aty);
                        }
                        non_div_posts.push(self.snapshot_binding_states());
                    }
                }

                if non_div_posts.len() == 1 {
                    self.restore_binding_states(&non_div_posts[0]);
                } else if non_div_posts.len() > 1 {
                    let mut df_plans = Vec::new();
                    self.merge_multi_branch_states(&pre, &non_div_posts, expr.span, expr.id, &mut df_plans);
                    if !df_plans.is_empty() {
                        self.drop_flags.insert(expr.id, df_plans);
                    }
                }
                if !match_bts.is_empty() {
                    self.expr_borrows.insert(expr.id, match_bts);
                }
                if let Some(eb) = match_eb {
                    self.expr_elem_borrows.insert(expr.id, eb);
                }
                if !match_fb.is_empty() {
                    self.expr_field_borrows.insert(expr.id, match_fb);
                }
                let ty = res_ty.unwrap_or(if arms.is_empty() { HirType::Unit } else { HirType::Never });
                self.record_node(expr.id, ty.clone(), eff);
                (ty, eff)
            }
            ExprKind::ParReduce {
                init,
                var_id,
                var,
                var_span,
                iter,
                body,
                ..
            } => {
                let (init_ty, init_eff) = self.check_expr(init);
                let (iter_ty, iter_eff) = self.check_expr(iter);
                let elem_ty = match iter_ty {
                    HirType::Range { elem, .. } => *elem,
                    _ => HirType::UInt(64),
                };
                let pre_loop = self.snapshot_loop_states();
                self.loop_entry_stack.push(pre_loop.clone());
                self.push_scope(ScopeKind::Loop, self.current_region());
                self.record_node(*var_id, elem_ty.clone(), effect::PURE);
                self.bind_var(*var_id, var.clone(), elem_ty, false, None, *var_span);
                self.check_par_loop_body(var, body);
                let (_, b_eff) = self.check_block(body, None);
                let exit = self.pop_scope(body.span);
                self.scope_exits.insert(expr.id, exit);
                self.loop_entry_stack.pop();
                self.verify_loop_invariance(&pre_loop, body.span);
                let eff = init_eff | iter_eff | b_eff | effect::PARALLEL_FORK;
                self.record_node(expr.id, init_ty.clone(), eff);
                (init_ty, eff)
            }
            ExprKind::Closure { params, body, .. } => {
                self.check_closure(expr.id, expr.span, params, body)
            }
        }
    }

    fn check_place_expr(&mut self, expr: &Expr) -> (HirType, u16) {
        match &expr.kind {
            ExprKind::Index { target, indices } => {
                let (tty, mut eff) = self.check_place_expr(target);
                for idx in indices {
                    let (_, ie) = self.check_expr(idx);
                    eff |= ie;
                }
                let rtty = self.resolve_infer(&tty);
                let is_opaque_packed = match &rtty {
                    HirType::Tensor { elem, .. } => {
                        matches!(elem.as_ref(), HirType::Trit2 | HirType::Bit1)
                    }
                    HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => matches!(
                        inner.as_ref(),
                        HirType::Tensor { elem, .. }
                            if matches!(elem.as_ref(), HirType::Trit2 | HirType::Bit1)
                    ),
                    _ => false,
                };
                if is_opaque_packed {
                    self.diag(
                        "E_TYPE_MISMATCH",
                        "cannot directly index opaque packed `tensor<t2>`/`tensor<b1>`; use `bitnet_*` kernels",
                        expr.span,
                        Some(expr.id),
                    );
                }
                let is_range_subslice = indices.len() == 1
                    && matches!(&indices[0].kind, ExprKind::Range { .. });
                let res = if is_range_subslice {
                    match rtty {
                        HirType::Slice { elem }
                        | HirType::RefSlice { elem, .. }
                        | HirType::Array { elem, .. } => HirType::Slice { elem },
                        HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => {
                            match *inner {
                                HirType::Slice { elem }
                                | HirType::RefSlice { elem, .. }
                                | HirType::Array { elem, .. } => HirType::Slice { elem },
                                other => {
                                    self.diag(
                                        "E_TYPE_MISMATCH",
                                        format!("cannot range-slice non-slice/array type `{:?}`", other),
                                        expr.span,
                                        Some(expr.id),
                                    );
                                    other
                                }
                            }
                        }
                        HirType::Infer(_) | HirType::Never | HirType::TypeParam { .. } => {
                            self.fresh_infer()
                        }
                        other => {
                            self.diag(
                                "E_TYPE_MISMATCH",
                                format!("cannot range-slice non-slice/array type `{:?}`", other),
                                expr.span,
                                Some(expr.id),
                            );
                            other
                        }
                    }
                } else {
                    match rtty {
                        HirType::QReg { .. } => HirType::QBit,
                        HirType::Slice { elem }
                        | HirType::RefSlice { elem, .. }
                        | HirType::Array { elem, .. } => *elem,
                        HirType::Tensor { elem, .. } => *elem,
                        HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => match *inner {
                            HirType::Slice { elem }
                            | HirType::RefSlice { elem, .. }
                            | HirType::Array { elem, .. } => *elem,
                            HirType::Tensor { elem, .. } => *elem,
                            HirType::QReg { .. } => HirType::QBit,
                            other => other,
                        },
                        _ => self.fresh_infer(),
                    }
                };
                self.record_node(expr.id, res.clone(), eff | effect::MEM_READ);
                (res, eff | effect::MEM_READ)
            }
            ExprKind::FieldAccess { target, field } => {
                let (tty, teff) = self.check_place_expr(target);
                let res = if let Some((name, fields, _)) = self.resolve_soa_for_field(&tty) {
                    if field == "len" {
                        HirType::UInt(64)
                    } else if let Some((_, t, _, _)) = fields.iter().find(|(n, _, _, _)| n == field) {
                        HirType::Slice {
                            elem: Box::new(t.clone()),
                        }
                    } else {
                        self.diag(
                            "E_UNKNOWN_FIELD",
                            format!("no column `{field}` on soa table `{name}`"),
                            expr.span,
                            Some(expr.id),
                        );
                        self.fresh_infer()
                    }
                } else if field == "len" && self.resolve_slice_or_array_for_len(&tty) {
                    HirType::UInt(64)
                } else if let Some((name, fields)) = self.resolve_struct_for_field(&tty) {
                    if let Some((_, t, _)) = fields.iter().find(|(n, _, _)| n == field) {
                        t.clone()
                    } else {
                        self.diag(
                            "E_UNKNOWN_FIELD",
                            format!("no field `{field}` on struct `{name}`"),
                            expr.span,
                            Some(expr.id),
                        );
                        self.fresh_infer()
                    }
                } else {
                    self.fresh_infer()
                };
                self.record_node(expr.id, res.clone(), teff | effect::MEM_READ);
                (res, teff | effect::MEM_READ)
            }
            _ => self.check_expr_with_mode(expr, false),
        }
    }

    fn check_call(
        &mut self,
        call_id: NodeId,
        call_span: Span,
        callee: &Expr,
        args: &[Arg],
        in_region: Option<&str>,
    ) -> (HirType, u16) {
        if let Some(rname) = in_region {
            if !self.named_regions.contains_key(rname) {
                self.diag(
                    "E_NO_ACTIVE_REGION",
                    format!("region `{rname}` is not active in scope"),
                    call_span,
                    Some(call_id),
                );
            }
        }
        // Method call syntax: receiver.method(args) or callable struct field `s.cb(args)`
        if let ExprKind::FieldAccess { target, field } = &callee.kind {
            let (recv_ty, mut eff) = self.check_expr_with_mode(target, false);
            let mut arg_tys = Vec::with_capacity(args.len());
            for a in args {
                let (aty, ae) = self.check_expr_with_mode(&a.value, true);
                eff |= ae;
                arg_tys.push((aty, a.span, a.value.id));
            }
            let resolved_recv = self.resolve_infer(&recv_ty);
            let mut base_recv = resolved_recv.clone();
            for _ in 0..16 {
                base_recv = self.resolve_infer(&base_recv);
                match base_recv {
                    HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => {
                        base_recv = *inner;
                    }
                    HirType::Named(ref name) => {
                        if let Some(alias) = self.type_aliases.get(name) {
                            base_recv = alias.clone();
                        } else if let Some((m, variants)) = self.enums.get(name) {
                            base_recv = HirType::Enum {
                                name: name.clone(),
                                mode: *m,
                                variants: variants.clone(),
                            };
                            break;
                        } else {
                            break;
                        }
                    }
                    _ => break,
                }
            }

            let res_ty = match (field.as_str(), &base_recv) {
                ("as_flat", HirType::Tensor { elem, .. }) => {
                    if matches!(elem.as_ref(), HirType::Trit2 | HirType::Bit1) {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            "cannot view opaque packed `tensor<t2>`/`tensor<b1>` as flat slice via `as_flat()`",
                            call_span,
                            Some(call_id),
                        );
                    }
                    HirType::Ref {
                        region: resolved_recv
                            .region_bound()
                            .or_else(|| Some(self.current_region())),
                        inner: Box::new(HirType::Slice { elem: elem.clone() }),
                    }
                }
                ("as_flat_mut", HirType::Tensor { elem, .. }) => {
                    if matches!(elem.as_ref(), HirType::Trit2 | HirType::Bit1) {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            "cannot view opaque packed `tensor<t2>`/`tensor<b1>` as flat mutable slice via `as_flat_mut()`",
                            call_span,
                            Some(call_id),
                        );
                    }
                    HirType::MutRef {
                        region: resolved_recv
                            .region_bound()
                            .or_else(|| Some(self.current_region())),
                        inner: Box::new(HirType::Slice { elem: elem.clone() }),
                    }
                }
                ("reshape", HirType::Tensor { elem, .. }) => {
                    if matches!(elem.as_ref(), HirType::Trit2 | HirType::Bit1) {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            "cannot reshape opaque packed `tensor<t2>`/`tensor<b1>`",
                            call_span,
                            Some(call_id),
                        );
                    }
                    eff |= effect::REGION_ALLOC;
                    let reg = if self.current_region() > 0 {
                        Some(self.current_region())
                    } else {
                        None
                    };
                    HirType::Tensor {
                        elem: elem.clone(),
                        rank: 2,
                        region: reg,
                    }
                }
                (
                    "len",
                    HirType::Tensor { .. }
                    | HirType::Slice { .. }
                    | HirType::RefSlice { .. }
                    | HirType::Array { .. }
                    | HirType::SoaTable { .. }
                    | HirType::Str
                    | HirType::QReg { .. },
                ) => {
                    eff |= effect::MEM_READ;
                    HirType::UInt(64)
                }
                (
                    "rows" | "cols" | "bytes_packed" | "bytes_200bpw",
                    HirType::Tensor { .. },
                ) => {
                    eff |= effect::MEM_READ;
                    HirType::UInt(64)
                }
                (
                    "apply_1q" | "apply_2q_svd" | "apply_2q_pair" | "move_center",
                    HirType::Mps { .. },
                ) => {
                    eff |= effect::MEM_WRITE;
                    HirType::Unit
                }
                (
                    "expectation_local" | "exp_zz" | "bond_entropy" | "truncation_error" | "norm2",
                    HirType::Mps { .. },
                ) => {
                    eff |= effect::MEM_READ;
                    HirType::Float(64)
                }
                ("max_bond_dim" | "peak_bytes" | "n_qubits", HirType::Mps { .. }) => {
                    eff |= effect::MEM_READ;
                    HirType::UInt(64)
                }
                ("to_dense", HirType::Mps { .. }) => {
                    eff |= effect::MEM_READ | effect::MEM_WRITE;
                    HirType::Int(32)
                }
                ("clone", HirType::Mps { .. }) => {
                    eff |= effect::MEM_READ;
                    base_recv.clone()
                }
                (_, _) => {
                    if let Some((sname, fields)) = self.resolve_struct_for_field(&resolved_recv) {
                        if let Some((_, fty, _)) = fields.iter().find(|(n, _, _)| n == field) {
                            let rfty = self.resolve_infer(fty);
                            match rfty {
                                HirType::Fn { params, ret, .. } => {
                                    if params.len() != arg_tys.len() {
                                        self.diag(
                                            "E_ARG_COUNT",
                                            format!(
                                                "callable field `{sname}.{field}` expects {} argument(s), got {}",
                                                params.len(),
                                                arg_tys.len()
                                            ),
                                            call_span,
                                            Some(call_id),
                                        );
                                    } else {
                                        for (i, (pt, (at, aspan, aid))) in
                                            params.iter().zip(arg_tys.iter()).enumerate()
                                        {
                                            self.check_types_compatible(pt, at, *aspan, *aid);
                                            if let Some(a) = args.get(i) {
                                                self.check_contextual_int_literals(&a.value, pt);
                                            }
                                        }
                                    }
                                    eff |= effect::MEM_READ;
                                    (*ret).clone()
                                }
                                HirType::Infer(_) | HirType::TypeParam { .. } => {
                                    eff |= effect::MEM_READ;
                                    self.fresh_infer()
                                }
                                other => {
                                    self.diag(
                                        "E_NOT_CALLABLE",
                                        format!(
                                            "field `{field}` on struct `{sname}` has type `{other:?}` and is not callable"
                                        ),
                                        call_span,
                                        Some(call_id),
                                    );
                                    self.fresh_infer()
                                }
                            }
                        } else {
                            self.diag(
                                "E_UNKNOWN_METHOD",
                                format!(
                                    "no method or callable field `{field}` found for struct `{sname}`"
                                ),
                                call_span,
                                Some(call_id),
                            );
                            self.fresh_infer()
                        }
                    } else if matches!(
                        base_recv,
                        HirType::Infer(_)
                            | HirType::Never
                            | HirType::TypeParam { .. }
                            | HirType::Named(_)
                    ) {
                        self.fresh_infer()
                    } else {
                        self.diag(
                            "E_UNKNOWN_METHOD",
                            format!("no method `{field}` found for type `{base_recv:?}`"),
                            call_span,
                            Some(call_id),
                        );
                        self.fresh_infer()
                    }
                }
            };
            self.check_call_arg_borrows(call_id, args);
            self.record_node(callee.id, HirType::Unit, effect::PURE);
            self.record_node(call_id, res_ty.clone(), eff);
            return (res_ty, eff);
        }

        // Direct function / builtin call
        let callee_name = match &callee.kind {
            ExprKind::Path(p) => Some(p.as_joined()),
            _ => None,
        };

        // First-class `SoaTable::new(len) [in region_name]` constructor
        if let Some(cname) = callee_name.as_deref() {
            if let Some((tname, mname)) = cname.split_once("::") {
                if mname == "new" {
                    if let Some((mode, fields)) = self.soa_tables.get(tname).cloned() {
                        self.record_node(callee.id, HirType::Unit, effect::PURE);
                        let mut eff = effect::REGION_ALLOC;
                        if args.len() != 1 {
                            self.diag(
                                "E_ARG_COUNT",
                                format!(
                                    "`{tname}::new` expects 1 length argument, got {}",
                                    args.len()
                                ),
                                call_span,
                                Some(call_id),
                            );
                        }
                        for (idx, a) in args.iter().enumerate() {
                            let (aty, ae) = self.check_expr_with_mode(&a.value, false);
                            eff |= ae;
                            if idx == 0 {
                                let rty = self.resolve_infer(&aty);
                                if !matches!(
                                    rty,
                                    HirType::Int(_)
                                        | HirType::UInt(_)
                                        | HirType::Infer(_)
                                        | HirType::Never
                                        | HirType::TypeParam { .. }
                                ) {
                                    self.diag(
                                        "E_TYPE_MISMATCH",
                                        format!(
                                            "`{tname}::new` length must be an integer, got `{rty:?}`"
                                        ),
                                        a.span,
                                        Some(a.value.id),
                                    );
                                }
                            }
                        }
                        if self.in_qkernel {
                            self.diag(
                                "E_HIDDEN_ALLOC",
                                "soa table region allocation is not allowed inside qkernel",
                                call_span,
                                Some(call_id),
                            );
                        }
                        let rid = if let Some(rname) = in_region {
                            self.named_regions.get(rname).copied().unwrap_or(0)
                        } else {
                            let cur = self.current_region();
                            if cur == 0 {
                                self.diag(
                                    "E_NO_ACTIVE_REGION",
                                    format!(
                                        "`{tname}::new(...)` requires an active lexical region (or explicit `in region_name`)"
                                    ),
                                    call_span,
                                    Some(call_id),
                                );
                            }
                            cur
                        };
                        let res_ty = HirType::SoaTable {
                            name: tname.to_string(),
                            mode,
                            fields,
                            region: Some(rid),
                        };
                        self.record_node(call_id, res_ty.clone(), eff);
                        self.node_regions.insert(call_id, rid);
                        return (res_ty, eff);
                    }
                }
            }
        }

        // Special builtin: `dup(x)`
        if callee_name.as_deref() == Some("dup") {
            self.record_node(callee.id, HirType::Unit, effect::PURE);
            if args.len() != 1 {
                self.diag("E_ARG_COUNT", "dup() expects 1 argument", call_span, Some(call_id));
                let t = self.fresh_infer();
                self.record_node(call_id, t.clone(), effect::PURE);
                return (t, effect::PURE);
            }
            let (arg_ty, mut eff) = self.check_expr_with_mode(&args[0].value, false);
            if arg_ty.is_quantum() {
                self.diag(
                    "E_QUANTUM_CLONE",
                    "cannot duplicate quantum state (`qbit`/`qreg`): forbidden by Quantum No-Cloning Theorem",
                    args[0].span,
                    Some(args[0].value.id),
                );
            } else if !arg_ty.satisfies_dup() {
                self.diag(
                    "E_NOT_DUP",
                    format!("type `{:?}` does not satisfy `Dup`", arg_ty),
                    args[0].span,
                    Some(args[0].value.id),
                );
            } else if arg_ty.mode() == Mode::Aff && self.current_region() == 0 {
                self.diag(
                    "E_NO_ACTIVE_REGION",
                    "duplicating affine buffer requires an active lexical region",
                    call_span,
                    Some(call_id),
                );
            }
            if arg_ty.mode() == Mode::Aff {
                eff |= effect::REGION_ALLOC;
            }
            self.add_linearity_flag(call_id, linearity::EXPLICIT_DUP);
            self.record_node(call_id, arg_ty.clone(), eff);
            return (arg_ty, eff);
        }

        // Special builtin: `grad(|x| loss(x), param)`
        if callee_name.as_deref() == Some("grad") {
            self.record_node(callee.id, HirType::Unit, effect::PURE);
            if args.len() < 2 {
                self.diag("E_ARG_COUNT", "grad() expects (closure, param)", call_span, Some(call_id));
                let t = self.fresh_infer();
                self.record_node(call_id, t.clone(), effect::TENSOR_AD);
                return (t, effect::TENSOR_AD);
            }
            let (param_ty, p_eff) = self.check_expr_with_mode(&args[1].value, false);
            let mut grad_ty = match &param_ty {
                HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => (**inner).clone(),
                other => other.clone(),
            };
            if !grad_ty.is_scalar() && self.current_region() == 0 {
                self.diag(
                    "E_NO_ACTIVE_REGION",
                    "non-scalar `grad(...)` requires an active lexical `region` for gradient allocation",
                    call_span,
                    Some(call_id),
                );
            }
            if let HirType::Tensor { region, .. } = &mut grad_ty {
                if self.current_region() > 0 {
                    *region = Some(self.current_region());
                }
            }
            let (_, c_eff) = self.check_expr_with_mode(&args[0].value, false);
            let res_ty = HirType::Tuple(vec![HirType::Float(64), grad_ty]);
            let eff = p_eff | c_eff | effect::TENSOR_AD | effect::REGION_ALLOC;
            self.record_node(call_id, res_ty.clone(), eff);
            return (res_ty, eff);
        }

        // Builtin quantum / runtime operations (only when not shadowed by a user-defined function).
        // NOTE: `check_call_arg_borrows` MUST run AFTER argument checking in each branch below
        // so `node_types`, `expr_borrows`, and `closure_captured_borrows` are already populated!
        if let Some(name) = callee_name.as_deref() {
            if !self.fns.contains_key(name) {
                if let Some((ret_ty, q_eff)) =
                    self.check_builtin_call(name, call_id, call_span, args)
                {
                    self.check_call_arg_borrows(call_id, args);
                    self.record_node(callee.id, HirType::Unit, effect::PURE);
                    self.record_node(call_id, ret_ty.clone(), q_eff);
                    return (ret_ty, q_eff);
                }
            }
        }

        // Struct constructor call (e.g. `Box(qreg<2>())`, `FnBox(g)`, `RefBox(&a[0])`)
        if let Some(sdef) = callee_name.as_ref().and_then(|n| self.struct_defs.get(n).cloned()) {
            self.record_node(callee.id, HirType::Unit, effect::PURE);
            let mut eff = effect::PURE;
            let mut arg_tys = Vec::with_capacity(args.len());
            for a in args {
                let (aty, ae) = self.check_expr_with_mode(&a.value, true);
                eff |= ae;
                arg_tys.push((aty, a.span, a.value.id));
            }
            if arg_tys.len() != sdef.fields.len() {
                self.diag(
                    "E_ARG_COUNT",
                    format!(
                        "struct `{}` expects {} field(s), got {}",
                        sdef.name,
                        sdef.fields.len(),
                        arg_tys.len()
                    ),
                    call_span,
                    Some(call_id),
                );
            }
            let mut tparams = HashMap::new();
            for tp in &sdef.type_params {
                if let TypeParamKind::Type { mode, name, bound } = &tp.kind {
                    tparams.insert(
                        name.clone(),
                        (mode.unwrap_or(Mode::Aff), bound.as_deref() == Some("Dup")),
                    );
                }
            }
            let mut subst: HashMap<String, HirType> = HashMap::new();
            let mut concrete_fields = Vec::new();
            let mut field_sup = Mode::Copy;
            for (i, f) in sdef.fields.iter().enumerate() {
                let f_tpl = self.resolve_type_expr(&f.ty, &tparams, &HashMap::new());
                if let Some((aty, aspan, aid)) = arg_tys.get(i) {
                    collect_type_param_subst(&f_tpl, aty, &mut subst);
                    let expected = substitute_type_params(&f_tpl, &subst);
                    self.check_types_compatible(&expected, aty, *aspan, *aid);
                    if let Some(a) = args.get(i) {
                        self.check_contextual_int_literals(&a.value, &expected);
                    }
                    let final_fty = if matches!(expected, HirType::TypeParam { .. } | HirType::Infer(_)) {
                        aty.clone()
                    } else if aty.region_bound().is_some() {
                        attach_region(expected, aty.region_bound())
                    } else {
                        expected
                    };
                    field_sup = mode_sup(field_sup, final_fty.mode());
                    concrete_fields.push((f.name.clone(), final_fty, f.is_pub));
                } else {
                    field_sup = mode_sup(field_sup, f_tpl.mode());
                    concrete_fields.push((f.name.clone(), f_tpl, f.is_pub));
                }
            }
            let mode = match sdef.mode {
                Some(m) => {
                    if mode_rank(field_sup) > mode_rank(m) {
                        self.diag(
                            "E_MODE_MISMATCH",
                            format!(
                                "struct `{}` declared `{:?}` cannot contain `{:?}` field",
                                sdef.name, m, field_sup
                            ),
                            call_span,
                            Some(call_id),
                        );
                    }
                    m
                }
                None => field_sup,
            };
            let res_ty = HirType::Struct {
                name: sdef.name,
                mode,
                fields: concrete_fields,
            };
            self.check_call_arg_borrows(call_id, args);
            let mut all_bts = Vec::new();
            let mut field_bts: HashMap<String, Vec<BorrowTarget>> = HashMap::new();
            for (i, f) in sdef.fields.iter().enumerate() {
                if let Some(a) = args.get(i) {
                    let mut fb = Vec::new();
                    self.extract_all_borrow_targets(&a.value, &mut fb);
                    if !fb.is_empty() {
                        for bt in &fb {
                            if !all_bts.contains(bt) {
                                all_bts.push(bt.clone());
                            }
                        }
                        field_bts.insert(f.name.clone(), fb);
                    }
                }
            }
            if !field_bts.is_empty() {
                self.expr_field_borrows.insert(call_id, field_bts);
            }
            if !all_bts.is_empty() {
                self.expr_borrows.insert(call_id, all_bts);
            }
            self.record_node(call_id, res_ty.clone(), eff);
            return (res_ty, eff);
        }

        // Enum variant constructor call (e.g. `OptRef::Some(&a[0])`, `BoxT::Has(t)`)
        if let Some(cname) = callee_name.as_deref() {
            if let Some((ename, vname)) = cname.split_once("::") {
                if let Some(edef) = self.enum_defs.get(ename).cloned() {
                    if let Some(vdef) = edef.variants.iter().find(|v| v.name == vname) {
                        self.record_node(callee.id, HirType::Unit, effect::PURE);
                        let mut eff = effect::PURE;
                        let mut arg_tys = Vec::with_capacity(args.len());
                        for a in args {
                            let (aty, ae) = self.check_expr_with_mode(&a.value, true);
                            eff |= ae;
                            arg_tys.push((aty, a.span, a.value.id));
                        }
                        if arg_tys.len() != vdef.payload.len() {
                            self.diag(
                                "E_ARG_COUNT",
                                format!(
                                    "variant `{}::{}` expects {} argument(s), got {}",
                                    ename,
                                    vname,
                                    vdef.payload.len(),
                                    arg_tys.len()
                                ),
                                call_span,
                                Some(call_id),
                            );
                        }
                        let mut tparams = HashMap::new();
                        for tp in &edef.type_params {
                            if let TypeParamKind::Type { mode, name, bound } = &tp.kind {
                                tparams.insert(
                                    name.clone(),
                                    (mode.unwrap_or(Mode::Aff), bound.as_deref() == Some("Dup")),
                                );
                            }
                        }
                        let mut subst: HashMap<String, HirType> = HashMap::new();
                        for (i, pty) in vdef.payload.iter().enumerate() {
                            let tpl = self.resolve_type_expr(pty, &tparams, &HashMap::new());
                            if let Some((aty, _, _)) = arg_tys.get(i) {
                                collect_type_param_subst(&tpl, aty, &mut subst);
                            }
                        }
                        let mut concrete_variants = Vec::new();
                        let mut var_sup = Mode::Copy;
                        for var in &edef.variants {
                            let mut pts = Vec::new();
                            for (i, pty) in var.payload.iter().enumerate() {
                                let tpl = self.resolve_type_expr(pty, &tparams, &HashMap::new());
                                let expected = substitute_type_params(&tpl, &subst);
                                let final_pt = if var.name == vname {
                                    if let Some((aty, aspan, aid)) = arg_tys.get(i) {
                                        self.check_types_compatible(&expected, aty, *aspan, *aid);
                                        if let Some(a) = args.get(i) {
                                            self.check_contextual_int_literals(&a.value, &expected);
                                        }
                                        if aty.region_bound().is_some() {
                                            attach_region(expected, aty.region_bound())
                                        } else {
                                            expected
                                        }
                                    } else {
                                        expected
                                    }
                                } else {
                                    expected
                                };
                                var_sup = mode_sup(var_sup, final_pt.mode());
                                pts.push(final_pt);
                            }
                            concrete_variants.push((var.name.clone(), pts));
                        }
                        let mode = edef.mode.unwrap_or(var_sup);
                        let res_ty = HirType::Enum {
                            name: edef.name,
                            mode,
                            variants: concrete_variants,
                        };
                        self.check_call_arg_borrows(call_id, args);
                        let mut all_bts = Vec::new();
                        for a in args {
                            self.extract_all_borrow_targets(&a.value, &mut all_bts);
                        }
                        if !all_bts.is_empty() {
                            self.expr_borrows.insert(call_id, all_bts);
                        }
                        self.record_node(call_id, res_ty.clone(), eff);
                        return (res_ty, eff);
                    }
                }
            }
        }

        // User-defined / extern / closure call
        let fn_info = callee_name.as_ref().and_then(|n| self.fns.get(n).cloned());
        let (callee_ty, mut eff) = if fn_info.is_some() {
            self.record_node(callee.id, HirType::Unit, effect::PURE);
            (None, effect::PURE)
        } else {
            // Calling a variable / closure (consumes if `lin` or `aff` move-capture)
            let (cty, ceff) = self.check_expr_with_mode(callee, true);
            (Some(cty), ceff)
        };

        let expected_params: Vec<HirType> = if let Some(ref fi) = fn_info {
            if fi.is_extern {
                eff |= effect::FFI_CALL;
            }
            if fi.is_qkernel {
                eff |= effect::QUANTUM_MEASURE;
            }
            fi.params.iter().map(|(_, t, _)| t.clone()).collect()
        } else if let Some(HirType::Fn { params, .. }) = &callee_ty {
            params.clone()
        } else {
            Vec::new()
        };

        let has_known_arity = fn_info.is_some()
            || matches!(
                callee_ty.as_ref().map(|t| self.resolve_infer(t)),
                Some(HirType::Fn { .. })
            );
        if has_known_arity && args.len() != expected_params.len() {
            self.diag(
                "E_ARG_COUNT",
                format!(
                    "call expects {} argument(s), got {}",
                    expected_params.len(),
                    args.len()
                ),
                call_span,
                Some(call_id),
            );
        }

        let mut subst: HashMap<String, HirType> = HashMap::new();
        let mut arg_types = Vec::with_capacity(args.len());
        for (i, a) in args.iter().enumerate() {
            let consume = expected_params
                .get(i)
                .map(|pt| !matches!(pt, HirType::Ref { .. } | HirType::MutRef { .. }) && pt.mode() != Mode::Copy)
                .unwrap_or(true);
            let (aty, ae) = self.check_expr_with_mode(&a.value, consume);
            eff |= ae;
            if let Some(pt) = expected_params.get(i) {
                if matches!(pt, HirType::Ref { .. }) && aty.is_quantum() {
                    self.diag(
                        "E_QUANTUM_SHARED_BORROW",
                        "cannot pass quantum state by shared `&` reference",
                        a.span,
                        Some(a.value.id),
                    );
                }
                collect_type_param_subst(pt, &aty, &mut subst);
                let expected_pt = substitute_type_params(pt, &subst);
                self.unify_infer(&expected_pt, &aty);
                let expected_pt = self.resolve_infer(&expected_pt);
                let resolved_aty = self.resolve_infer(&aty);
                self.check_types_compatible(&expected_pt, &resolved_aty, a.span, a.value.id);
                self.check_contextual_int_literals(&a.value, &expected_pt);
            }
            arg_types.push(aty);
        }

        self.check_call_arg_borrows(call_id, args);

        let ret_ty = if let Some(fi) = fn_info {
            let mut rt = substitute_type_params(&fi.ret_type, &subst);
            if !fi.ret_region_from_params.is_empty() {
                let mut ret_bts = Vec::new();
                for &idx in &fi.ret_region_from_params {
                    if let Some(arg) = args.get(idx) {
                        self.extract_all_borrow_targets(&arg.value, &mut ret_bts);
                    }
                }
                if !ret_bts.is_empty() {
                    self.expr_borrows.insert(call_id, ret_bts);
                }
                let max_arg_reg = fi
                    .ret_region_from_params
                    .iter()
                    .filter_map(|&idx| arg_types.get(idx).and_then(|t| t.region_bound()))
                    .filter(|&r| r < 10000)
                    .max();
                if let Some(rid) = max_arg_reg {
                    rt = attach_region(rt, Some(rid));
                }
            }
            self.resolve_infer(&rt)
        } else if let Some(HirType::Fn { ret, .. }) = callee_ty {
            let r = self.resolve_infer(&ret);
            if self.type_can_hold_borrow(&r) {
                let mut ret_bts = Vec::new();
                self.extract_all_borrow_targets(callee, &mut ret_bts);
                for a in args {
                    self.extract_all_borrow_targets(&a.value, &mut ret_bts);
                }
                if !ret_bts.is_empty() {
                    self.expr_borrows.insert(call_id, ret_bts);
                }
            }
            r
        } else {
            self.fresh_infer()
        };
        self.record_node(call_id, ret_ty.clone(), eff);
        (ret_ty, eff)
    }

    fn check_builtin_call(
        &mut self,
        name: &str,
        call_id: NodeId,
        call_span: Span,
        args: &[Arg],
    ) -> Option<(HirType, u16)> {
        match name {
            "h" | "x" | "y" | "z" | "s" | "sdg" | "t" | "tdg" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 1 `&mut qbit` argument, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::QUANTUM_UNITARY;
                if let Some(a) = args.first() {
                    let (ty, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                    if !matches!(&ty, HirType::MutRef { inner, .. } if matches!(inner.as_ref(), HirType::QBit | HirType::Infer(_)))
                    {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!("{name}() requires `&mut qbit`, got `{ty:?}`"),
                            a.span,
                            Some(a.value.id),
                        );
                    }
                }
                Some((HirType::Unit, eff))
            }
            "rx" | "ry" | "rz" => {
                if args.len() != 2 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 2 arguments (`&mut qbit`, angle), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::QUANTUM_UNITARY;
                if let Some(a0) = args.first() {
                    let (ty0, ae0) = self.check_expr_with_mode(&a0.value, false);
                    eff |= ae0;
                    if !matches!(&ty0, HirType::MutRef { inner, .. } if matches!(inner.as_ref(), HirType::QBit | HirType::Infer(_)))
                    {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!("{name}() first argument must be `&mut qbit`, got `{ty0:?}`"),
                            a0.span,
                            Some(a0.value.id),
                        );
                    }
                }
                if let Some(a1) = args.get(1) {
                    let (ty1, ae1) = self.check_expr_with_mode(&a1.value, false);
                    eff |= ae1;
                    if !matches!(ty1, HirType::Float(_) | HirType::Infer(_)) {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!("{name}() angle argument must be float, got `{ty1:?}`"),
                            a1.span,
                            Some(a1.value.id),
                        );
                    }
                }
                Some((HirType::Unit, eff))
            }
            "cnot" | "cx" | "cz" | "swap" => {
                if args.len() != 2 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 2 `&mut qbit` arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::QUANTUM_UNITARY;
                for a in args {
                    let (ty, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                    if !matches!(&ty, HirType::MutRef { inner, .. } if matches!(inner.as_ref(), HirType::QBit | HirType::Infer(_)))
                    {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!("{name}() requires `&mut qbit`, got `{ty:?}`"),
                            a.span,
                            Some(a.value.id),
                        );
                    }
                }
                Some((HirType::Unit, eff))
            }
            "mz" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("mz() expects 1 `&mut qbit` argument, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::QUANTUM_MEASURE;
                if let Some(a) = args.first() {
                    let (ty, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                    if !matches!(&ty, HirType::MutRef { inner, .. } if matches!(inner.as_ref(), HirType::QBit | HirType::Infer(_)))
                    {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!("mz() requires `&mut qbit`, got `{ty:?}`"),
                            a.span,
                            Some(a.value.id),
                        );
                    }
                }
                Some((HirType::Bool, eff))
            }
            "reset_q" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("reset_q() expects 1 `&mut qbit` argument, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::QUANTUM_MEASURE;
                if let Some(a) = args.first() {
                    let (ty, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                    if !matches!(&ty, HirType::MutRef { inner, .. } if matches!(inner.as_ref(), HirType::QBit | HirType::Infer(_)))
                    {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!("reset_q() requires `&mut qbit`, got `{ty:?}`"),
                            a.span,
                            Some(a.value.id),
                        );
                    }
                }
                Some((HirType::Unit, eff))
            }
            "mps_last_truncation_error" => {
                if !args.is_empty() {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("mps_last_truncation_error() expects 0 arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                Some((HirType::Float(64), effect::MEM_READ))
            }
            "mps_last_max_bond_dim" => {
                if !args.is_empty() {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("mps_last_max_bond_dim() expects 0 arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                Some((HirType::UInt(64), effect::MEM_READ))
            }
            "measure" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("measure() expects 1 `qbit` argument, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::QUANTUM_MEASURE;
                if let Some(a) = args.first() {
                    let (ty, ae) = self.check_expr_with_mode(&a.value, true);
                    eff |= ae;
                    if !matches!(ty, HirType::QBit | HirType::Infer(_)) {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!("measure() requires owned `qbit`, got `{ty:?}`"),
                            a.span,
                            Some(a.value.id),
                        );
                    }
                }
                Some((HirType::Bool, eff))
            }
            "measure_all" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("measure_all() expects 1 `qreg` argument, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::QUANTUM_MEASURE;
                let mut len = None;
                if let Some(a) = args.first() {
                    let (ty, ae) = self.check_expr_with_mode(&a.value, true);
                    eff |= ae;
                    match ty {
                        HirType::QReg { dim, .. } => len = dim,
                        HirType::Infer(_) => {}
                        other => {
                            self.diag(
                                "E_TYPE_MISMATCH",
                                format!("measure_all() requires owned `qreg`, got `{other:?}`"),
                                a.span,
                                Some(a.value.id),
                            );
                        }
                    }
                }
                Some((
                    HirType::Array {
                        elem: Box::new(HirType::Bool),
                        len,
                    },
                    eff,
                ))
            }
            "reset" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("reset() expects 1 quantum argument, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::QUANTUM_MEASURE;
                if let Some(a) = args.first() {
                    let (ty, ae) = self.check_expr_with_mode(&a.value, true);
                    eff |= ae;
                    if !matches!(ty, HirType::QBit | HirType::QReg { .. } | HirType::Infer(_)) {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!("reset() requires owned `qbit` or `qreg`, got `{ty:?}`"),
                            a.span,
                            Some(a.value.id),
                        );
                    }
                }
                Some((HirType::Unit, eff))
            }
            "drop" => {
                if args.len() != 1 {
                    self.diag("E_ARG_COUNT", "drop() expects 1 argument", call_span, Some(call_id));
                }
                let mut eff = effect::PURE;
                for a in args {
                    let (_, ae) = self.check_expr_with_mode(&a.value, true);
                    eff |= ae;
                }
                Some((HirType::Unit, eff))
            }
            "split_at" => {
                if args.len() != 2 {
                    self.diag("E_ARG_COUNT", "split_at() expects 2 arguments", call_span, Some(call_id));
                }
                let mut eff = effect::PURE;
                if let Some(a0) = args.first() {
                    let (ty0, ae0) = self.check_expr_with_mode(&a0.value, true);
                    eff |= ae0;
                    if !matches!(ty0, HirType::QReg { .. } | HirType::Infer(_)) {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!("split_at() first argument must be `qreg`, got `{ty0:?}`"),
                            a0.span,
                            Some(a0.value.id),
                        );
                    }
                }
                if let Some(a1) = args.get(1) {
                    let (_, ae1) = self.check_expr_with_mode(&a1.value, false);
                    eff |= ae1;
                }
                let q = HirType::QReg {
                    dim: None,
                    dim_name: None,
                };
                Some((HirType::Tuple(vec![q.clone(), q]), eff))
            }
            "Mps::zeros" => {
                if args.len() != 2 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("Mps::zeros() expects 2 arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::REGION_ALLOC;
                for a in args {
                    let (_, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                }
                Some((
                    HirType::Mps {
                        elem: Box::new(HirType::Float(64)),
                    },
                    eff,
                ))
            }
            "Mps::from_product" | "Mps::from_bits" => {
                if args.len() != 3 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 3 arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::REGION_ALLOC;
                for a in args {
                    let (_, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                }
                Some((
                    HirType::Mps {
                        elem: Box::new(HirType::Float(64)),
                    },
                    eff,
                ))
            }
            "exp_zz" => {
                if args.len() != 3 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("exp_zz() expects 3 arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ;
                for a in args {
                    let (_, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                }
                Some((HirType::Float(64), eff))
            }
            "now_ns" => {
                if !args.is_empty() {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("now_ns() expects 0 arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL;
                for a in args {
                    let (_, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                }
                Some((HirType::UInt(64), eff))
            }
            "prng_f64" | "prng_u64" => {
                if args.len() != 2 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 2 arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::PURE;
                for a in args {
                    let (_, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                }
                let ret = if name == "prng_u64" {
                    HirType::UInt(64)
                } else {
                    HirType::Float(64)
                };
                Some((ret, eff))
            }
            "print_i64" | "print_f64" | "print_f32" | "print_bool" | "print_str" | "eprint_i64"
            | "eprint_f64" | "eprint_str" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 1 argument, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL;
                for a in args {
                    let (_, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                    if matches!(name, "print_i64" | "eprint_i64") {
                        self.check_contextual_int_literals(&a.value, &HirType::Int(64));
                    }
                }
                Some((HirType::Unit, eff))
            }
            "sqrt" | "sin" | "cos" | "tan" | "atan" | "abs" | "fabs" | "exp" | "log" | "tanh"
            | "floor" | "ceil" | "round" | "relu" | "gelu" | "silu" | "sigmoid"
            | "softmax" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 1 argument, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::PURE;
                let mut arg0_ty = None;
                for (i, a) in args.iter().enumerate() {
                    let (ty, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                    if i == 0 {
                        arg0_ty = Some(ty);
                    }
                }
                let ret = match (name, arg0_ty) {
                    ("relu" | "gelu" | "silu" | "sigmoid" | "softmax", Some(t)) => t,
                    (
                        "abs",
                        Some(t @ (HirType::Int(_) | HirType::UInt(_) | HirType::Float(_))),
                    ) => t,
                    (_, Some(t @ HirType::Float(_))) => t,
                    _ => HirType::Float(64),
                };
                Some((ret, eff))
            }
            "wrapping_add" | "wrapping_sub" | "wrapping_mul" => {
                if args.len() != 2 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 2 arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::PURE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (ty, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                    tys.push(ty);
                }
                let is_unsuffixed_int = |e: &Expr| {
                    matches!(
                        &e.kind,
                        ExprKind::Literal(Literal::Int { suffix: None, .. })
                    )
                };
                let ret = if tys.len() == 2 {
                    let (t0, t1) = (&tys[0], &tys[1]);
                    let is_int = |t: &HirType| {
                        matches!(t, HirType::Int(8 | 16 | 32 | 64) | HirType::UInt(8 | 16 | 32 | 64))
                    };
                    if is_int(t0) && is_int(t1) {
                        if t0 == t1 {
                            self.check_contextual_int_literals(&args[0].value, t0);
                            self.check_contextual_int_literals(&args[1].value, t1);
                            t0.clone()
                        } else if is_unsuffixed_int(&args[1].value) {
                            self.check_contextual_int_literals(&args[1].value, t0);
                            t0.clone()
                        } else if is_unsuffixed_int(&args[0].value) {
                            self.check_contextual_int_literals(&args[0].value, t1);
                            t1.clone()
                        } else {
                            self.diag(
                                "E_TYPE_MISMATCH",
                                format!(
                                    "{name}() expects two matching integer operands, got {t0:?} and {t1:?}"
                                ),
                                call_span,
                                Some(call_id),
                            );
                            t0.clone()
                        }
                    } else if matches!(t0, HirType::Infer(_) | HirType::Never) && is_int(t1) {
                        t1.clone()
                    } else if is_int(t0) && matches!(t1, HirType::Infer(_) | HirType::Never) {
                        t0.clone()
                    } else if matches!(t0, HirType::Infer(_) | HirType::Never)
                        && matches!(t1, HirType::Infer(_) | HirType::Never)
                    {
                        HirType::UInt(32)
                    } else {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!(
                                "{name}() expects integer operands (`u32`/`i32`/`u64`/`i64`), got {t0:?} and {t1:?}"
                            ),
                            call_span,
                            Some(call_id),
                        );
                        HirType::UInt(32)
                    }
                } else {
                    HirType::UInt(32)
                };
                Some((ret, eff))
            }
            "rotl32" | "rotr32" => {
                if args.len() != 2 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 2 arguments (val: u32, shift: u32), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::PURE;
                for (i, a) in args.iter().enumerate() {
                    let (ty, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                    let ok = matches!(ty, HirType::UInt(32) | HirType::Infer(_) | HirType::Never)
                        || (matches!(
                            &a.value.kind,
                            ExprKind::Literal(Literal::Int { suffix: None, .. })
                        ))
                        || (i == 1 && matches!(ty, HirType::Int(32) | HirType::UInt(8 | 16 | 64)));
                    if !ok {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!("{name}() argument #{} expects `u32`, got {ty:?}", i + 1),
                            a.span,
                            Some(a.value.id),
                        );
                    }
                }
                Some((HirType::UInt(32), eff))
            }
            "rotl64" | "rotr64" => {
                if args.len() != 2 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 2 arguments (val: u64, shift: u32/u64), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::PURE;
                for (i, a) in args.iter().enumerate() {
                    let (ty, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                    let ok = if i == 0 {
                        matches!(ty, HirType::UInt(64) | HirType::Infer(_) | HirType::Never)
                            || matches!(
                                &a.value.kind,
                                ExprKind::Literal(Literal::Int { suffix: None, .. })
                            )
                    } else {
                        matches!(
                            ty,
                            HirType::UInt(8 | 16 | 32 | 64)
                                | HirType::Int(32 | 64)
                                | HirType::Infer(_)
                                | HirType::Never
                        )
                    };
                    if !ok {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!(
                                "{name}() argument #{} expects `{}`, got {ty:?}",
                                i + 1,
                                if i == 0 { "u64" } else { "u32 or u64" }
                            ),
                            a.span,
                            Some(a.value.id),
                        );
                    }
                }
                Some((HirType::UInt(64), eff))
            }
            "bswap16" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 1 argument (val: u16), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::PURE;
                for a in args {
                    let (ty, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                    let ok = matches!(ty, HirType::UInt(16) | HirType::Infer(_) | HirType::Never)
                        || matches!(
                            &a.value.kind,
                            ExprKind::Literal(Literal::Int { suffix: None, .. })
                        );
                    if !ok {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!("{name}() expects `u16`, got {ty:?}"),
                            a.span,
                            Some(a.value.id),
                        );
                    }
                }
                Some((HirType::UInt(16), eff))
            }
            "bswap32" | "clz32" | "ctz32" | "popcnt32" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 1 argument (val: u32), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::PURE;
                for a in args {
                    let (ty, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                    let ok = matches!(ty, HirType::UInt(32) | HirType::Infer(_) | HirType::Never)
                        || matches!(
                            &a.value.kind,
                            ExprKind::Literal(Literal::Int { suffix: None, .. })
                        );
                    if !ok {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!("{name}() expects `u32`, got {ty:?}"),
                            a.span,
                            Some(a.value.id),
                        );
                    }
                }
                Some((HirType::UInt(32), eff))
            }
            "bswap64" | "clz64" | "ctz64" | "popcnt64" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 1 argument (val: u64), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::PURE;
                for a in args {
                    let (ty, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                    let ok = matches!(ty, HirType::UInt(64) | HirType::Infer(_) | HirType::Never)
                        || matches!(
                            &a.value.kind,
                            ExprKind::Literal(Literal::Int { suffix: None, .. })
                        );
                    if !ok {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!("{name}() expects `u64`, got {ty:?}"),
                            a.span,
                            Some(a.value.id),
                        );
                    }
                }
                Some((HirType::UInt(64), eff))
            }
            "bitcast_f32_u32" | "bitcast_u32_f32" | "bitcast_f64_u64" | "bitcast_u64_f64" => {
                let (exp_in, ret_ty) = match name {
                    "bitcast_f32_u32" => (HirType::Float(32), HirType::UInt(32)),
                    "bitcast_u32_f32" => (HirType::UInt(32), HirType::Float(32)),
                    "bitcast_f64_u64" => (HirType::Float(64), HirType::UInt(64)),
                    _ => (HirType::UInt(64), HirType::Float(64)),
                };
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 1 argument, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::PURE;
                for a in args {
                    let (ty, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                    let ok = ty == exp_in
                        || matches!(ty, HirType::Infer(_) | HirType::Never)
                        || (matches!(exp_in, HirType::UInt(_))
                            && matches!(
                                &a.value.kind,
                                ExprKind::Literal(Literal::Int { suffix: None, .. })
                            ));
                    if !ok {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!("{name}() expects `{exp_in:?}`, got {ty:?}"),
                            a.span,
                            Some(a.value.id),
                        );
                    }
                }
                Some((ret_ty, eff))
            }
            "load_le32" | "load_be32" => {
                if args.len() != 2 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 2 arguments (buf: &[u8], offset: usize), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (ty, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                    tys.push(ty);
                }
                if args.len() == 2 {
                    self.check_v23_buf(name, 0, &args[0], &tys[0], &HirType::UInt(8), false);
                    self.check_v23_usize(name, 1, &args[1], &tys[1]);
                }
                Some((HirType::UInt(32), eff))
            }
            "store_le32" | "store_be32" => {
                if args.len() != 3 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "{name}() expects 3 arguments (buf: &mut [u8], offset: usize, val: u32), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (ty, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                    tys.push(ty);
                }
                if args.len() == 3 {
                    self.check_v23_buf(name, 0, &args[0], &tys[0], &HirType::UInt(8), true);
                    self.check_v23_usize(name, 1, &args[1], &tys[1]);
                    let ok = matches!(tys[2], HirType::UInt(32) | HirType::Infer(_) | HirType::Never)
                        || matches!(
                            &args[2].value.kind,
                            ExprKind::Literal(Literal::Int { suffix: None, .. })
                        );
                    if !ok {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!("{name}() argument #3 expects `u32`, got {:?}", tys[2]),
                            args[2].span,
                            Some(args[2].value.id),
                        );
                    }
                }
                Some((HirType::Unit, eff))
            }
            "pow" | "atan2" | "min" | "max" | "bias_relu" => {
                if args.len() != 2 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 2 arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::PURE;
                let mut arg0_ty = None;
                for (i, a) in args.iter().enumerate() {
                    let (ty, ae) = self.check_expr_with_mode(&a.value, false);
                    eff |= ae;
                    if i == 0 {
                        arg0_ty = Some(ty);
                    }
                }
                let ret = match (name, arg0_ty) {
                    ("bias_relu", Some(t)) => t,
                    ("pow" | "atan2", Some(t @ HirType::Float(_))) => t,
                    ("pow" | "atan2", _) => HirType::Float(64),
                    (_, Some(t @ (HirType::Int(_) | HirType::UInt(_) | HirType::Float(_)))) => t,
                    _ => HirType::Float(64),
                };
                Some((ret, eff))
            }
            "bitnet_gemm_t2_cpu" => {
                if args.len() != 5 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "bitnet_gemm_t2_cpu() expects 5 arguments (w, x_batch, y_batch, batch, scale), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 5 {
                    self.check_bitnet_weight_tensor(name, 0, &args[0], &tys[0], &HirType::Trit2);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Float(32), false);
                    self.check_v23_buf(name, 2, &args[2], &tys[2], &HirType::Float(32), true);
                    self.check_v23_usize(name, 3, &args[3], &tys[3]);
                    self.check_v23_float(name, 4, &args[4], &tys[4]);
                }
                Some((HirType::Int(32), eff))
            }
            "bitnet_pack_t2" | "bitnet_pack_b1" => {
                if args.len() != 3 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 3 arguments (src_i8, rows, cols), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::REGION_ALLOC;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 3 {
                    self.check_v23_buf(name, 0, &args[0], &tys[0], &HirType::Int(8), false);
                    self.check_v23_usize(name, 1, &args[1], &tys[1]);
                    self.check_v23_usize(name, 2, &args[2], &tys[2]);
                }
                // Packed ternary/binary tensors (`tensor<t2>`/`tensor<b1>`) are heap-RAII handles
                // (`phase_bitnet_cpu_t2_pack_i8` / `b1_pack_i8`, freed via RAII `phase_bitnet_cpu_*_free`),
                // NOT region-slab allocations — so they safely escape temporary staging `region`s!
                let elem = if name == "bitnet_pack_t2" {
                    HirType::Trit2
                } else {
                    HirType::Bit1
                };
                Some((
                    HirType::Tensor {
                        elem: Box::new(elem),
                        rank: 2,
                        region: None,
                    },
                    eff,
                ))
            }
            "bitnet_gemv_t2"
            | "bitnet_gemv_t2_cpu"
            | "bitnet_gemv_t2_gpu"
            | "bitnet_ref_gemv_t2"
            | "bitnet_gemv_b1"
            | "bitnet_gemv_b1_cpu"
            | "bitnet_gemv_b1_gpu"
            | "bitnet_ref_gemv_b1" => {
                if args.len() != 4 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 4 arguments (w, x, y, scale), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 4 {
                    let expected_w_elem = if matches!(
                        name,
                        "bitnet_gemv_t2"
                            | "bitnet_gemv_t2_cpu"
                            | "bitnet_gemv_t2_gpu"
                            | "bitnet_ref_gemv_t2"
                    ) {
                        HirType::Trit2
                    } else {
                        HirType::Bit1
                    };
                    self.check_bitnet_weight_tensor(name, 0, &args[0], &tys[0], &expected_w_elem);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Float(32), false);
                    self.check_v23_buf(name, 2, &args[2], &tys[2], &HirType::Float(32), true);
                    self.check_v23_float(name, 3, &args[3], &tys[3]);
                }
                Some((HirType::Unit, eff))
            }
            "flash_gqa_decode" | "flash_gqa_decode_cpu" => {
                if args.len() != 10 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "{name}() expects 10 arguments (q, k_cache, v_cache, out, n_heads, n_kv_heads, head_dim, seq_len, kv_stride, pos), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 10 {
                    self.check_v23_buf(name, 0, &args[0], &tys[0], &HirType::Float(32), false);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Float(32), false);
                    self.check_v23_buf(name, 2, &args[2], &tys[2], &HirType::Float(32), false);
                    self.check_v23_buf(name, 3, &args[3], &tys[3], &HirType::Float(32), true);
                    for i in 4..10 {
                        self.check_v23_usize(name, i, &args[i], &tys[i]);
                    }
                }
                Some((HirType::Int(64), eff))
            }
            "bitnet_llm_init" => {
                if args.len() != 10 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "bitnet_llm_init() expects 10 arguments (n_layers, d_model, n_heads, n_kv_heads, head_dim, d_ff, vocab, seq0, kv_stride, seed), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 10 {
                    for i in 0..9 {
                        self.check_v23_usize(name, i, &args[i], &tys[i]);
                    }
                    self.check_v23_u64(name, 9, &args[9], &tys[9]);
                }
                Some((HirType::UInt(64), eff))
            }
            "bitnet_decode_step" => {
                if args.len() != 4 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "bitnet_decode_step() expects 4 arguments (handle, token_id, cur_seq, mode), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 4 {
                    self.check_v23_u64(name, 0, &args[0], &tys[0]);
                    self.check_v23_u32(name, 1, &args[1], &tys[1]);
                    self.check_v23_usize(name, 2, &args[2], &tys[2]);
                    self.check_v23_u32(name, 3, &args[3], &tys[3]);
                }
                Some((HirType::UInt(32), eff))
            }
            "bitnet_llm_reset_kv" | "bitnet_llm_free" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 1 argument (handle), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 1 {
                    self.check_v23_u64(name, 0, &args[0], &tys[0]);
                }
                Some((HirType::Unit, eff))
            }
            "bitnet_llm_verify_numerics" => {
                if args.len() != 4 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "bitnet_llm_verify_numerics() expects 4 arguments (handle, token_id, cur_seq, out_metrics), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 4 {
                    self.check_v23_u64(name, 0, &args[0], &tys[0]);
                    self.check_v23_u32(name, 1, &args[1], &tys[1]);
                    self.check_v23_usize(name, 2, &args[2], &tys[2]);
                    self.check_v23_buf(name, 3, &args[3], &tys[3], &HirType::Float(64), true);
                }
                Some((HirType::Int(64), eff))
            }
            "bitnet_bench_m5" => {
                if args.len() != 4 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "bitnet_bench_m5() expects 4 arguments (config_id, seq_len, lm_mode, out_metrics), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL | effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 4 {
                    self.check_v23_u32(name, 0, &args[0], &tys[0]);
                    self.check_v23_usize(name, 1, &args[1], &tys[1]);
                    self.check_v23_u32(name, 2, &args[2], &tys[2]);
                    self.check_v23_buf(name, 3, &args[3], &tys[3], &HirType::Float(64), true);
                }
                Some((HirType::Int(64), eff))
            }
            "bitnet_vocab_encode" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("bitnet_vocab_encode() expects 1 argument (word), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::PURE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 1 {
                    self.check_v23_str(name, 0, &args[0], &tys[0]);
                }
                Some((HirType::UInt(32), eff))
            }
            "bitnet_vocab_print" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("bitnet_vocab_print() expects 1 argument (tok_id), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 1 {
                    self.check_v23_u32(name, 0, &args[0], &tys[0]);
                }
                Some((HirType::Unit, eff))
            }
            "bitnet_live_allocs" | "bitnet_live_bytes" => {
                if !args.is_empty() {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 0 arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                Some((HirType::Int(64), effect::MEM_READ))
            }
            /* ================================================================
             * V2.3 First-Class Native Symplectic Bifurcation (QUBO) Builtins
             * ================================================================ */
            "sb_solve_qubo" | "sb_solve_qubo_cpu" | "sb_solve_qubo_gpu" => {
                if args.len() != 6 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "{name}() expects 6 arguments (q_mat, out_bits, n, n_steps, n_replicas, seed), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 6 {
                    self.check_v23_buf(name, 0, &args[0], &tys[0], &HirType::Float(32), false);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Int(32), true);
                    self.check_v23_usize(name, 2, &args[2], &tys[2]);
                    self.check_v23_usize(name, 3, &args[3], &tys[3]);
                    self.check_v23_usize(name, 4, &args[4], &tys[4]);
                    self.check_v23_u64(name, 5, &args[5], &tys[5]);
                }
                Some((HirType::Float(64), eff))
            }
            "sb_solve_qubo_mode" | "sb_solve_qubo_mode_gpu" => {
                if args.len() != 8 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "{name}() expects 8 arguments (q_mat, out_bits, n, n_steps, n_replicas, p_planes, mode, seed), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 8 {
                    self.check_v23_buf(name, 0, &args[0], &tys[0], &HirType::Float(32), false);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Int(32), true);
                    self.check_v23_usize(name, 2, &args[2], &tys[2]);
                    self.check_v23_usize(name, 3, &args[3], &tys[3]);
                    self.check_v23_usize(name, 4, &args[4], &tys[4]);
                    self.check_v23_usize(name, 5, &args[5], &tys[5]);
                    self.check_v23_i32_flag(name, 6, &args[6], &tys[6]);
                    self.check_v23_u64(name, 7, &args[7], &tys[7]);
                }
                Some((HirType::Float(64), eff))
            }
            "sb_qubo_energy" => {
                if args.len() != 3 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "sb_qubo_energy() expects 3 arguments (q_mat, bits, n), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 3 {
                    self.check_v23_buf(name, 0, &args[0], &tys[0], &HirType::Float(32), false);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Int(32), false);
                    self.check_v23_usize(name, 2, &args[2], &tys[2]);
                }
                Some((HirType::Float(64), eff))
            }
            "sb_replan_tactical" => {
                if args.len() != 6 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "sb_replan_tactical() expects 6 arguments (gi_squad, out_stances, num_squads, n_steps, frame_id, seed), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 6 {
                    self.check_v23_buf(name, 0, &args[0], &tys[0], &HirType::Float(32), false);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Int(32), true);
                    self.check_v23_usize(name, 2, &args[2], &tys[2]);
                    self.check_v23_usize(name, 3, &args[3], &tys[3]);
                    self.check_v23_u64(name, 4, &args[4], &tys[4]);
                    self.check_v23_u64(name, 5, &args[5], &tys[5]);
                }
                Some((HirType::Float(64), eff))
            }
            "sb_last_backend" => {
                if !args.is_empty() {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("sb_last_backend() expects 0 arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                Some((HirType::Int(32), effect::MEM_READ))
            }
            "sb_live_allocs" | "sb_live_bytes" => {
                if !args.is_empty() {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 0 arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                Some((HirType::Int(64), effect::MEM_READ))
            }
            /* ================================================================
             * V2.3 First-Class Native Octree-QTT + Metal 3D + AD Builtins
             * ================================================================ */
            "qtt_compress_l1sh" | "qtt_compress_scalar" => {
                if args.len() != 3 && args.len() != 4 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "{name}() expects 3 or 4 arguments ([dense_vol,] side, max_chi, rel_tol), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL | effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 4 {
                    self.check_v23_buf(name, 0, &args[0], &tys[0], &HirType::Float(32), false);
                    self.check_v23_usize(name, 1, &args[1], &tys[1]);
                    self.check_v23_usize(name, 2, &args[2], &tys[2]);
                    self.check_v23_float(name, 3, &args[3], &tys[3]);
                } else if args.len() == 3 {
                    self.check_v23_usize(name, 0, &args[0], &tys[0]);
                    self.check_v23_usize(name, 1, &args[1], &tys[1]);
                    self.check_v23_float(name, 2, &args[2], &tys[2]);
                }
                Some((HirType::Int(64), eff))
            }
            "qtt_decompress_brick" => {
                if args.len() != 6 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "qtt_decompress_brick() expects 6 arguments (handle, bx, by, bz, dyn_gain, out_brick), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 6 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                    self.check_v23_usize(name, 1, &args[1], &tys[1]);
                    self.check_v23_usize(name, 2, &args[2], &tys[2]);
                    self.check_v23_usize(name, 3, &args[3], &tys[3]);
                    self.check_v23_float(name, 4, &args[4], &tys[4]);
                    self.check_v23_buf(name, 5, &args[5], &tys[5], &HirType::Float(32), true);
                }
                Some((HirType::Int(32), eff))
            }
            "qtt_eval_voxel" => {
                if args.len() != 5 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "qtt_eval_voxel() expects 5 arguments (handle, x, y, z, channel), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 5 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                    self.check_v23_usize(name, 1, &args[1], &tys[1]);
                    self.check_v23_usize(name, 2, &args[2], &tys[2]);
                    self.check_v23_usize(name, 3, &args[3], &tys[3]);
                    self.check_v23_usize(name, 4, &args[4], &tys[4]);
                }
                Some((HirType::Float(32), eff))
            }
            "qtt_metal_upload_sample" => {
                if args.len() != 8 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "qtt_metal_upload_sample() expects 8 arguments (handle, brick_coords, n_bricks, coords_xyzw, out_rgba, n_queries, dyn_gain, filter_mode), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL | effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 8 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Int(32), false);
                    self.check_v23_usize(name, 2, &args[2], &tys[2]);
                    self.check_v23_buf(name, 3, &args[3], &tys[3], &HirType::Float(32), false);
                    self.check_v23_buf(name, 4, &args[4], &tys[4], &HirType::Float(32), true);
                    self.check_v23_usize(name, 5, &args[5], &tys[5]);
                    self.check_v23_float(name, 6, &args[6], &tys[6]);
                    self.check_v23_i32_flag(name, 7, &args[7], &tys[7]);
                }
                Some((HirType::Int(32), eff))
            }
            "qtt_ad_step" => {
                if args.len() != 7 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "qtt_ad_step() expects 7 arguments (handle, probe_xyz, targets, n_probes, lr, weight_decay, trainable_cores), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 7 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Int(32), false);
                    self.check_v23_buf(name, 2, &args[2], &tys[2], &HirType::Float(32), false);
                    self.check_v23_usize(name, 3, &args[3], &tys[3]);
                    self.check_v23_float(name, 4, &args[4], &tys[4]);
                    self.check_v23_float(name, 5, &args[5], &tys[5]);
                    self.check_v23_usize(name, 6, &args[6], &tys[6]);
                }
                Some((HirType::Float(64), eff))
            }
            "qtt_ad_verify_fd" => {
                if args.len() != 5 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "qtt_ad_verify_fd() expects 5 arguments (handle, probe_xyz, targets, n_probes, samples_per_core), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 5 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Int(32), false);
                    self.check_v23_buf(name, 2, &args[2], &tys[2], &HirType::Float(32), false);
                    self.check_v23_usize(name, 3, &args[3], &tys[3]);
                    self.check_v23_usize(name, 4, &args[4], &tys[4]);
                }
                Some((HirType::Float(64), eff))
            }
            "qtt_side"
            | "qtt_channels"
            | "qtt_compressed_bytes"
            | "qtt_dense_bytes"
            | "qtt_max_rank" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 1 argument (handle), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 1 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                }
                Some((HirType::Int(64), eff))
            }
            "qtt_rmse" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("qtt_rmse() expects 1 argument (handle), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 1 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                }
                Some((HirType::Float(64), eff))
            }
            "qtt_free" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("qtt_free() expects 1 argument (handle), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 1 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                }
                Some((HirType::Int(32), eff))
            }
            "qtt_gpu_shutdown" => {
                if !args.is_empty() {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("qtt_gpu_shutdown() expects 0 arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                Some((HirType::Unit, effect::FFI_CALL | effect::MEM_WRITE))
            }
            "qtt_live_allocs" | "qtt_live_bytes" => {
                if !args.is_empty() {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 0 arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                Some((HirType::Int(64), effect::MEM_READ))
            }
            /* ================================================================
             * V2.3 First-Class Native ABI-Hashed Live Hot-Reload Builtins
             * ================================================================ */
            "hot_reload_open" => {
                if args.len() != 1 && args.len() != 2 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "hot_reload_open() expects 1 or 2 arguments (path [, &world]), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL | effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if !args.is_empty() {
                    self.check_v23_str(name, 0, &args[0], &tys[0]);
                }
                if args.len() == 2 {
                    self.check_v23_world_ref(name, 1, &args[1], &tys[1], false);
                }
                Some((HirType::Int(64), eff))
            }
            "hot_reload_swap" => {
                if args.len() != 2 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "hot_reload_swap() expects 2 arguments (handle, path), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL | effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 2 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                    self.check_v23_str(name, 1, &args[1], &tys[1]);
                }
                Some((HirType::Int(32), eff))
            }
            "hot_reload_step" => {
                if args.len() != 4 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "hot_reload_step() expects 4 arguments (handle, &mut world, dt, frame), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL | effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 4 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                    self.check_v23_world_ref(name, 1, &args[1], &tys[1], true);
                    self.check_v23_float(name, 2, &args[2], &tys[2]);
                    self.check_v23_u64(name, 3, &args[3], &tys[3]);
                }
                Some((HirType::Int(32), eff))
            }
            "hot_reload_close" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "hot_reload_close() expects 1 argument (handle), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 1 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                }
                Some((HirType::Int(32), eff))
            }
            "hot_reload_epoch" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("hot_reload_epoch() expects 1 argument (handle), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 1 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                }
                Some((HirType::UInt(64), eff))
            }
            "hot_reload_last_swap_us" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("hot_reload_last_swap_us() expects 1 argument (handle), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 1 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                }
                Some((HirType::Float(64), eff))
            }
            "hot_reload_last_error" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("hot_reload_last_error() expects 1 argument (handle), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 1 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                }
                Some((HirType::Int(32), eff))
            }
            "hot_reload_plugin_version" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("hot_reload_plugin_version() expects 1 argument (handle), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 1 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                }
                Some((HirType::UInt(32), eff))
            }
            "hot_reload_live_allocs" | "hot_reload_live_bytes" => {
                if !args.is_empty() {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 0 arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                Some((HirType::Int(64), effect::MEM_READ))
            }
            /* ================================================================
             * V2.4 Native Frame Render (`write_ppm`) & SME2 MPO Builtins
             * ================================================================ */
            "write_ppm" => {
                if args.len() != 4 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "write_ppm() expects 4 arguments (path, width, height, rgb), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL | effect::MEM_READ;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 4 {
                    self.check_v23_str(name, 0, &args[0], &tys[0]);
                    self.check_v23_usize(name, 1, &args[1], &tys[1]);
                    self.check_v23_usize(name, 2, &args[2], &tys[2]);
                    self.check_v23_buf(name, 3, &args[3], &tys[3], &HirType::UInt(8), false);
                }
                Some((HirType::Int(32), eff))
            }
            "write_bytes" => {
                if args.len() != 2 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "write_bytes() expects 2 arguments (path, data), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL | effect::MEM_READ;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 2 {
                    self.check_v23_str(name, 0, &args[0], &tys[0]);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::UInt(8), false);
                }
                Some((HirType::Int(64), eff))
            }
            "read_bytes" => {
                if args.len() != 2 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "read_bytes() expects 2 arguments (path, buf), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL | effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 2 {
                    self.check_v23_str(name, 0, &args[0], &tys[0]);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::UInt(8), true);
                }
                Some((HirType::Int(64), eff))
            }
            "write_stdout_bytes" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "write_stdout_bytes() expects 1 argument (data), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL | effect::MEM_READ;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 1 {
                    self.check_v23_buf(name, 0, &args[0], &tys[0], &HirType::UInt(8), false);
                }
                Some((HirType::Int(64), eff))
            }
            "cli_arg_count" => {
                if !args.is_empty() {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("cli_arg_count() expects 0 arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                for a in args {
                    let _ = self.check_expr_with_mode(&a.value, false);
                }
                Some((HirType::Int(64), effect::FFI_CALL))
            }
            "cli_arg_bytes" => {
                if args.len() != 2 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "cli_arg_bytes() expects 2 arguments (idx, out), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 2 {
                    self.check_v23_usize(name, 0, &args[0], &tys[0]);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::UInt(8), true);
                }
                Some((HirType::Int(64), eff))
            }
            "mpo_export_f32" => {
                if args.len() != 2 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "mpo_export_f32() expects 2 arguments (handle, out_buf), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 2 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Float(32), true);
                }
                Some((HirType::Int(64), eff))
            }
            "mpo_import_f32" => {
                if args.len() != 2 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "mpo_import_f32() expects 2 arguments (handle, in_buf), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 2 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Float(32), false);
                }
                Some((HirType::Int(64), eff))
            }
            "tensor_rmsnorm_f32" => {
                if args.len() != 6 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "tensor_rmsnorm_f32() expects 6 arguments (x, weight, out, rows, dim, eps), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 6 {
                    self.check_v23_buf(name, 0, &args[0], &tys[0], &HirType::Float(32), false);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Float(32), false);
                    self.check_v23_buf(name, 2, &args[2], &tys[2], &HirType::Float(32), true);
                    self.check_v23_usize(name, 3, &args[3], &tys[3]);
                    self.check_v23_usize(name, 4, &args[4], &tys[4]);
                    self.check_v23_float(name, 5, &args[5], &tys[5]);
                }
                Some((HirType::Int(32), eff))
            }
            "tensor_silu_mul_f32" => {
                if args.len() != 4 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "tensor_silu_mul_f32() expects 4 arguments (gate, up, out, n), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 4 {
                    self.check_v23_buf(name, 0, &args[0], &tys[0], &HirType::Float(32), false);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Float(32), false);
                    self.check_v23_buf(name, 2, &args[2], &tys[2], &HirType::Float(32), true);
                    self.check_v23_usize(name, 3, &args[3], &tys[3]);
                }
                Some((HirType::Int(32), eff))
            }
            "tensor_softmax_f32" => {
                if args.len() != 4 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "tensor_softmax_f32() expects 4 arguments (x, out, rows, cols), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 4 {
                    self.check_v23_buf(name, 0, &args[0], &tys[0], &HirType::Float(32), false);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Float(32), true);
                    self.check_v23_usize(name, 2, &args[2], &tys[2]);
                    self.check_v23_usize(name, 3, &args[3], &tys[3]);
                }
                Some((HirType::Int(32), eff))
            }
            "tensor_rope_f32" => {
                if args.len() != 7 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "tensor_rope_f32() expects 7 arguments (q, k, n_heads, n_kv_heads, head_dim, pos, theta), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 7 {
                    self.check_v23_buf(name, 0, &args[0], &tys[0], &HirType::Float(32), true);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Float(32), true);
                    for i in 2..6 {
                        self.check_v23_usize(name, i, &args[i], &tys[i]);
                    }
                    self.check_v23_float(name, 6, &args[6], &tys[6]);
                }
                Some((HirType::Int(32), eff))
            }
            "tensor_kl_div_f32" => {
                if args.len() != 6 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "tensor_kl_div_f32() expects 6 arguments (student_logits, teacher_logits, grad_student, rows, vocab, temp), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 6 {
                    self.check_v23_buf(name, 0, &args[0], &tys[0], &HirType::Float(32), false);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Float(32), false);
                    self.check_v23_buf(name, 2, &args[2], &tys[2], &HirType::Float(32), true);
                    self.check_v23_usize(name, 3, &args[3], &tys[3]);
                    self.check_v23_usize(name, 4, &args[4], &tys[4]);
                    self.check_v23_float(name, 5, &args[5], &tys[5]);
                }
                Some((HirType::Float(64), eff))
            }
            "tensor_adamw_f32" => {
                if args.len() != 11 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "tensor_adamw_f32() expects 11 arguments (params, grads, m, v, n, lr, beta1, beta2, eps, wd, step), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 11 {
                    self.check_v23_buf(name, 0, &args[0], &tys[0], &HirType::Float(32), true);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Float(32), false);
                    self.check_v23_buf(name, 2, &args[2], &tys[2], &HirType::Float(32), true);
                    self.check_v23_buf(name, 3, &args[3], &tys[3], &HirType::Float(32), true);
                    self.check_v23_usize(name, 4, &args[4], &tys[4]);
                    for i in 5..10 {
                        self.check_v23_float(name, i, &args[i], &tys[i]);
                    }
                    self.check_v23_u64(name, 10, &args[10], &tys[10]);
                }
                Some((HirType::Int(32), eff))
            }
            "gpu_shader_load" => {
                if args.len() != 2 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "gpu_shader_load() expects 2 arguments (metal_src, kernel_name), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL | effect::MEM_READ;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 2 {
                    self.check_v23_str(name, 0, &args[0], &tys[0]);
                    self.check_v23_str(name, 1, &args[1], &tys[1]);
                }
                Some((HirType::Int(64), eff))
            }
            "gpu_dispatch_rgb" => {
                if args.len() != 5 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "gpu_dispatch_rgb() expects 5 arguments (shader, uniforms_f32, out_rgb, w, h), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL | effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 5 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Float(32), false);
                    self.check_v23_buf(name, 2, &args[2], &tys[2], &HirType::UInt(8), true);
                    self.check_v23_usize(name, 3, &args[3], &tys[3]);
                    self.check_v23_usize(name, 4, &args[4], &tys[4]);
                }
                Some((HirType::Int(32), eff))
            }
            "gpu_shader_free" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "gpu_shader_free() expects 1 argument (shader), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 1 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                }
                Some((HirType::Unit, eff))
            }
            "gpu_gfx_live_allocs" => {
                if !args.is_empty() {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("gpu_gfx_live_allocs() expects 0 arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                for a in args {
                    let _ = self.check_expr_with_mode(&a.value, false);
                }
                Some((HirType::Int(64), effect::FFI_CALL))
            }
            "mpo_create" => {
                if args.len() != 6 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "mpo_create() expects 6 arguments (d0, d1, d2, d3, chi, seed), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::FFI_CALL | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 6 {
                    for i in 0..5 {
                        self.check_v23_usize(name, i, &args[i], &tys[i]);
                    }
                    self.check_v23_u64(name, 5, &args[5], &tys[5]);
                }
                Some((HirType::Int(64), eff))
            }
            "mpo_forward" => {
                if args.len() != 4 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "mpo_forward() expects 4 arguments (handle, x, y, batch), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 4 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Float(32), false);
                    self.check_v23_buf(name, 2, &args[2], &tys[2], &HirType::Float(32), true);
                    self.check_v23_usize(name, 3, &args[3], &tys[3]);
                }
                Some((HirType::Int(32), eff))
            }
            "mpo_backward_adamw" => {
                if args.len() != 7 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "mpo_backward_adamw() expects 7 arguments (handle, x, dy, dx, batch, lr, weight_decay), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 7 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Float(32), false);
                    self.check_v23_buf(name, 2, &args[2], &tys[2], &HirType::Float(32), false);
                    self.check_v23_buf(name, 3, &args[3], &tys[3], &HirType::Float(32), true);
                    self.check_v23_usize(name, 4, &args[4], &tys[4]);
                    self.check_v23_float(name, 5, &args[5], &tys[5]);
                    self.check_v23_float(name, 6, &args[6], &tys[6]);
                }
                Some((HirType::Float(64), eff))
            }
            "mpo_verify_fd" => {
                if args.len() != 5 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!(
                            "mpo_verify_fd() expects 5 arguments (handle, x, dy, batch, samples_per_core), got {}",
                            args.len()
                        ),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ | effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 5 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                    self.check_v23_buf(name, 1, &args[1], &tys[1], &HirType::Float(32), false);
                    self.check_v23_buf(name, 2, &args[2], &tys[2], &HirType::Float(32), false);
                    self.check_v23_usize(name, 3, &args[3], &tys[3]);
                    self.check_v23_usize(name, 4, &args[4], &tys[4]);
                }
                Some((HirType::Float(64), eff))
            }
            "mpo_total_params" | "mpo_dim_total" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 1 argument (handle), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_READ;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 1 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                }
                Some((HirType::Int(64), eff))
            }
            "mpo_free" => {
                if args.len() != 1 {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("mpo_free() expects 1 argument (handle), got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                let mut eff = effect::MEM_WRITE;
                let mut tys = Vec::with_capacity(args.len());
                for a in args {
                    let (at, ae) = self.check_expr_with_mode(&a.value, false);
                    tys.push(at);
                    eff |= ae;
                }
                if args.len() == 1 {
                    self.check_v23_i64_handle(name, 0, &args[0], &tys[0]);
                }
                Some((HirType::Int(32), eff))
            }
            "mpo_live_allocs" | "mpo_live_bytes" => {
                if !args.is_empty() {
                    self.diag(
                        "E_ARG_COUNT",
                        format!("{name}() expects 0 arguments, got {}", args.len()),
                        call_span,
                        Some(call_id),
                    );
                }
                Some((HirType::Int(64), effect::MEM_READ))
            }
            _ => None,
        }
    }

    fn v23_buf_elem<'a>(ty: &'a HirType, require_mut: bool) -> Option<&'a HirType> {
        if require_mut {
            match ty {
                HirType::RefSlice { elem, is_mut: true, .. } => Some(elem.as_ref()),
                HirType::MutRef { inner, .. } => match inner.as_ref() {
                    HirType::Slice { elem }
                    | HirType::RefSlice { elem, is_mut: true, .. }
                    | HirType::Array { elem, .. }
                    | HirType::Tensor { elem, .. } => Some(elem.as_ref()),
                    // `&mut s` where `s` is already an `&mut [T]` slice value (e.g. from `alloc`)
                    HirType::MutRef { inner: inner2, .. } => match inner2.as_ref() {
                        HirType::Slice { elem } => Some(elem.as_ref()),
                        _ => None,
                    },
                    _ => None,
                },
                _ => None,
            }
        } else {
            match ty {
                HirType::Tensor { elem, .. } => Some(elem.as_ref()),
                HirType::RefSlice { elem, .. } => Some(elem.as_ref()),
                HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => {
                    match inner.as_ref() {
                        HirType::Slice { elem }
                        | HirType::RefSlice { elem, .. }
                        | HirType::Array { elem, .. }
                        | HirType::Tensor { elem, .. } => Some(elem.as_ref()),
                        // `&s` where `s` is already an `&[T]`/`&mut [T]` slice value (e.g. from `alloc`);
                        // reject true double-refs like `&(&tensor<f32>[4,4])` or `&(&[f32; 4])`!
                        HirType::Ref { inner: inner2, .. }
                        | HirType::MutRef { inner: inner2, .. } => match inner2.as_ref() {
                            HirType::Slice { elem } => Some(elem.as_ref()),
                            _ => None,
                        },
                        _ => None,
                    }
                }
                _ => None,
            }
        }
    }

    fn check_v23_buf(
        &mut self,
        fn_name: &str,
        arg_idx: usize,
        arg: &Arg,
        ty: &HirType,
        expected_elem: &HirType,
        require_mut: bool,
    ) {
        if matches!(ty, HirType::Infer(_) | HirType::Never) {
            return;
        }
        let ok = Self::v23_buf_elem(ty, require_mut)
            .is_some_and(|e| e == expected_elem || matches!(e, HirType::Infer(_) | HirType::Never));
        if !ok {
            let mut_str = if require_mut { "&mut " } else { "&" };
            self.diag(
                "E_TYPE_MISMATCH",
                format!(
                    "{fn_name}() argument #{} expects {mut_str}[{expected_elem:?}] (or matching array/tensor), got {ty:?}",
                    arg_idx + 1
                ),
                arg.span,
                Some(arg.value.id),
            );
        }
    }

    fn check_v23_usize(&mut self, fn_name: &str, arg_idx: usize, arg: &Arg, ty: &HirType) {
        if matches!(
            ty,
            HirType::UInt(32 | 64) | HirType::Int(32 | 64) | HirType::Infer(_) | HirType::Never
        ) {
            return;
        }
        self.diag(
            "E_TYPE_MISMATCH",
            format!(
                "{fn_name}() argument #{} expects integer size/index (`usize`), got {ty:?}",
                arg_idx + 1
            ),
            arg.span,
            Some(arg.value.id),
        );
    }

    fn check_v23_i64_handle(&mut self, fn_name: &str, arg_idx: usize, arg: &Arg, ty: &HirType) {
        if matches!(ty, HirType::Int(64) | HirType::Infer(_) | HirType::Never) {
            return;
        }
        self.diag(
            "E_TYPE_MISMATCH",
            format!(
                "{fn_name}() argument #{} expects handle `i64`, got {ty:?}",
                arg_idx + 1
            ),
            arg.span,
            Some(arg.value.id),
        );
    }

    fn check_v23_i32_flag(&mut self, fn_name: &str, arg_idx: usize, arg: &Arg, ty: &HirType) {
        if matches!(
            ty,
            HirType::Int(32 | 64) | HirType::Infer(_) | HirType::Never
        ) {
            return;
        }
        self.diag(
            "E_TYPE_MISMATCH",
            format!(
                "{fn_name}() argument #{} expects integer flag `i32`, got {ty:?}",
                arg_idx + 1
            ),
            arg.span,
            Some(arg.value.id),
        );
    }

    fn check_bitnet_weight_tensor(
        &mut self,
        fn_name: &str,
        arg_idx: usize,
        arg: &Arg,
        ty: &HirType,
        expected_elem: &HirType,
    ) {
        if matches!(ty, HirType::Infer(_) | HirType::Never) {
            return;
        }
        let ok = match ty {
            HirType::Tensor { elem, .. } => elem.as_ref() == expected_elem,
            HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => {
                matches!(inner.as_ref(), HirType::Tensor { elem, .. } if elem.as_ref() == expected_elem)
            }
            _ => false,
        };
        if !ok {
            self.diag(
                "E_TYPE_MISMATCH",
                format!(
                    "{fn_name}() argument #{} expects `&tensor<{expected_elem:?}>` (or `tensor<{expected_elem:?}>`), got {ty:?}",
                    arg_idx + 1
                ),
                arg.span,
                Some(arg.value.id),
            );
        }
    }

    fn check_v23_u32(&mut self, fn_name: &str, arg_idx: usize, arg: &Arg, ty: &HirType) {
        if matches!(
            ty,
            HirType::UInt(32 | 64) | HirType::Int(32 | 64) | HirType::Infer(_) | HirType::Never
        ) {
            return;
        }
        self.diag(
            "E_TYPE_MISMATCH",
            format!(
                "{fn_name}() argument #{} expects `u32`, got {ty:?}",
                arg_idx + 1
            ),
            arg.span,
            Some(arg.value.id),
        );
    }

    fn check_v23_u64(&mut self, fn_name: &str, arg_idx: usize, arg: &Arg, ty: &HirType) {
        if matches!(
            ty,
            HirType::UInt(32 | 64) | HirType::Int(32 | 64) | HirType::Infer(_) | HirType::Never
        ) {
            return;
        }
        self.diag(
            "E_TYPE_MISMATCH",
            format!(
                "{fn_name}() argument #{} expects `u64`, got {ty:?}",
                arg_idx + 1
            ),
            arg.span,
            Some(arg.value.id),
        );
    }

    fn check_v23_float(&mut self, fn_name: &str, arg_idx: usize, arg: &Arg, ty: &HirType) {
        if matches!(ty, HirType::Float(32 | 64) | HirType::Infer(_) | HirType::Never) {
            return;
        }
        self.diag(
            "E_TYPE_MISMATCH",
            format!(
                "{fn_name}() argument #{} expects floating-point scalar (`f32`/`f64`), got {ty:?}",
                arg_idx + 1
            ),
            arg.span,
            Some(arg.value.id),
        );
    }

    fn check_v23_str(&mut self, fn_name: &str, arg_idx: usize, arg: &Arg, ty: &HirType) {
        let ok = match ty {
            HirType::Str | HirType::Infer(_) | HirType::Never => true,
            HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => {
                matches!(inner.as_ref(), HirType::Str)
            }
            _ => false,
        };
        if !ok {
            self.diag(
                "E_TYPE_MISMATCH",
                format!(
                    "{fn_name}() argument #{} expects `str`, got {ty:?}",
                    arg_idx + 1
                ),
                arg.span,
                Some(arg.value.id),
            );
        }
    }

    fn check_v23_world_ref(
        &mut self,
        fn_name: &str,
        arg_idx: usize,
        arg: &Arg,
        ty: &HirType,
        require_mut: bool,
    ) {
        if matches!(ty, HirType::Infer(_) | HirType::Never) {
            return;
        }
        let is_world = |t: &HirType| matches!(t, HirType::Struct { .. } | HirType::SoaTable { .. });
        let ok = if require_mut {
            match ty {
                HirType::MutRef { inner, .. } => is_world(inner),
                HirType::Ptr { is_mut: true, inner } => is_world(inner),
                _ => false,
            }
        } else {
            match ty {
                HirType::Ref { inner, .. }
                | HirType::MutRef { inner, .. }
                | HirType::Ptr { inner, .. } => is_world(inner),
                other => is_world(other),
            }
        };
        if !ok {
            let exp = if require_mut {
                "&mut Struct / &mut SoaTable"
            } else {
                "&Struct / &SoaTable"
            };
            self.diag(
                "E_TYPE_MISMATCH",
                format!(
                    "{fn_name}() argument #{} expects {exp}, got {ty:?}",
                    arg_idx + 1
                ),
                arg.span,
                Some(arg.value.id),
            );
        }
    }

    /// Checks single-call argument-list borrow aliasing:
    /// - Two `&mut x` (or local borrow var `r` + `&x`) of the same place => `E_BORROW_ALIAS`
    /// - `&mut s[i], &mut s[j]` on `qreg` or slice/array/tensor:
    ///   - constant `i == j` => `E_BORROW_ALIAS`
    ///   - structurally equal `i, i` => `E_BORROW_ALIAS`
    ///   - constant `i != j` => OK statically
    ///   - dynamic `i, j` => OK in single-call arg list, recorded in `dynamic_disjoint_checks` (and `dynamic_qreg_checks` for `qreg`)
    fn check_call_arg_borrows(&mut self, call_id: NodeId, args: &[Arg]) {
        let pairs: Vec<(&Expr, Span)> = args.iter().map(|a| (&a.value, a.span)).collect();
        self.check_expr_list_borrows(call_id, &pairs, "call");
    }

    fn check_expr_list_borrows(&mut self, host_id: NodeId, exprs: &[(&Expr, Span)], context: &str) {
        #[derive(Clone)]
        struct ArgBorrow {
            target_id: NodeId,
            root: String,
            field_path: Vec<String>,
            is_mut: bool,
            is_qreg: bool,
            index: Option<ArgIndex>,
            span: Span,
            branch_path: Vec<(NodeId, usize)>,
        }
        #[derive(Clone)]
        enum ArgIndex {
            Const(u64, NodeId),
            Dyn(NodeId, Expr),
        }

        fn branches_mutually_exclusive(a: &[(NodeId, usize)], b: &[(NodeId, usize)]) -> bool {
            for &(na, ba) in a {
                for &(nb, bb) in b {
                    if na == nb && ba != bb {
                        return true;
                    }
                }
            }
            false
        }

        fn collect_arg_borrows(
            checker: &Checker,
            e: &Expr,
            span: Span,
            branch_path: &[(NodeId, usize)],
            borrows: &mut Vec<ArgBorrow>,
        ) {
            match &e.kind {
                ExprKind::Tuple(es) | ExprKind::Array(es) => {
                    for sub in es {
                        collect_arg_borrows(checker, sub, sub.span, branch_path, borrows);
                    }
                    return;
                }
                ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
                    if let Some(bts) = checker
                        .expr_borrows
                        .get(&e.id)
                        .or_else(|| checker.expr_borrows.get(&b.id))
                    {
                        if !bts.is_empty() {
                            for bt in bts {
                                borrows.push(ArgBorrow {
                                    target_id: bt.target_id,
                                    root: "<block>".to_string(),
                                    field_path: bt.field_path.clone(),
                                    is_mut: bt.is_mut,
                                    is_qreg: false,
                                    index: None,
                                    span,
                                    branch_path: branch_path.to_vec(),
                                });
                            }
                            return;
                        }
                    }
                    if let Some(tail) = &b.tail {
                        if let TailStmt::Expr(te) = tail.as_ref() {
                            collect_arg_borrows(checker, te, te.span, branch_path, borrows);
                        }
                    } else if let Some(Stmt::Tail(TailStmt::Expr(te))) = b.stmts.last() {
                        collect_arg_borrows(checker, te, te.span, branch_path, borrows);
                    }
                    return;
                }
                ExprKind::If {
                    then_block,
                    else_branch,
                    ..
                } => {
                    let mut bp0 = branch_path.to_vec();
                    bp0.push((e.id, 0));
                    if let Some(bts) = checker.expr_borrows.get(&then_block.id) {
                        if !bts.is_empty() {
                            for bt in bts {
                                borrows.push(ArgBorrow {
                                    target_id: bt.target_id,
                                    root: "<if>".to_string(),
                                    field_path: bt.field_path.clone(),
                                    is_mut: bt.is_mut,
                                    is_qreg: false,
                                    index: None,
                                    span: then_block.span,
                                    branch_path: bp0.clone(),
                                });
                            }
                        }
                    } else if let Some(tail) = &then_block.tail {
                        if let TailStmt::Expr(te) = tail.as_ref() {
                            collect_arg_borrows(checker, te, te.span, &bp0, borrows);
                        }
                    } else if let Some(Stmt::Tail(TailStmt::Expr(te))) = then_block.stmts.last() {
                        collect_arg_borrows(checker, te, te.span, &bp0, borrows);
                    }
                    if let Some(eb) = else_branch {
                        let mut bp1 = branch_path.to_vec();
                        bp1.push((e.id, 1));
                        match eb {
                            ElseBranch::Block(b) => {
                                if let Some(bts) = checker.expr_borrows.get(&b.id) {
                                    if !bts.is_empty() {
                                        for bt in bts {
                                            borrows.push(ArgBorrow {
                                                target_id: bt.target_id,
                                                root: "<else>".to_string(),
                                                field_path: bt.field_path.clone(),
                                                is_mut: bt.is_mut,
                                                is_qreg: false,
                                                index: None,
                                                span: b.span,
                                                branch_path: bp1.clone(),
                                            });
                                        }
                                    }
                                } else if let Some(tail) = &b.tail {
                                    if let TailStmt::Expr(te) = tail.as_ref() {
                                        collect_arg_borrows(checker, te, te.span, &bp1, borrows);
                                    }
                                } else if let Some(Stmt::Tail(TailStmt::Expr(te))) = b.stmts.last() {
                                    collect_arg_borrows(checker, te, te.span, &bp1, borrows);
                                }
                            }
                            ElseBranch::If(ie) => {
                                collect_arg_borrows(checker, ie, ie.span, &bp1, borrows);
                            }
                        }
                    }
                    return;
                }
                ExprKind::Match { arms, .. } => {
                    for (arm_idx, arm) in arms.iter().enumerate() {
                        let mut bpa = branch_path.to_vec();
                        bpa.push((e.id, arm_idx));
                        if let Some(bts) = checker.expr_borrows.get(&arm.id) {
                            if !bts.is_empty() {
                                for bt in bts {
                                    borrows.push(ArgBorrow {
                                        target_id: bt.target_id,
                                        root: "<match>".to_string(),
                                        field_path: bt.field_path.clone(),
                                        is_mut: bt.is_mut,
                                        is_qreg: false,
                                        index: None,
                                        span: arm.body.span,
                                        branch_path: bpa.clone(),
                                    });
                                }
                                continue;
                            }
                        }
                        collect_arg_borrows(checker, &arm.body, arm.body.span, &bpa, borrows);
                    }
                    return;
                }
                ExprKind::Cast { expr: inner, .. } => {
                    collect_arg_borrows(checker, inner, span, branch_path, borrows);
                    return;
                }
                ExprKind::Closure { .. } => {
                    if let Some(cbs) = checker.closure_captured_borrows.get(&e.id) {
                        for bt in cbs {
                            borrows.push(ArgBorrow {
                                target_id: bt.target_id,
                                root: "<closure>".to_string(),
                                field_path: bt.field_path.clone(),
                                is_mut: bt.is_mut,
                                is_qreg: false,
                                index: None,
                                span,
                                branch_path: branch_path.to_vec(),
                            });
                        }
                    }
                    return;
                }
                ExprKind::Call { callee, args, .. } => {
                    if let ExprKind::FieldAccess { target, field } = &callee.kind {
                        if field == "as_flat" || field == "as_flat_mut" {
                            let is_mut = field == "as_flat_mut";
                            if let Some(root) = checker.root_var_name(target) {
                                if let Some(b) = checker.lookup_var(&root) {
                                    let tid = b
                                        .is_borrow_of
                                        .as_ref()
                                        .map(|bt| bt.target_id)
                                        .unwrap_or(b.decl_id);
                                    borrows.push(ArgBorrow {
                                        target_id: tid,
                                        root,
                                        field_path: checker.extract_field_path(target),
                                        is_mut,
                                        is_qreg: false,
                                        index: None,
                                        span,
                                        branch_path: branch_path.to_vec(),
                                    });
                                }
                            }
                            return;
                        }
                    }
                    if let ExprKind::Path(p) = &callee.kind {
                        let cname = p.as_joined();
                        if let Some(fi) = checker.fns.get(&cname) {
                            for &idx in &fi.ret_region_from_params {
                                if let Some(arg) = args.get(idx) {
                                    collect_arg_borrows(
                                        checker,
                                        &arg.value,
                                        arg.span,
                                        branch_path,
                                        borrows,
                                    );
                                }
                            }
                            return;
                        }
                        let is_ctor = checker.struct_defs.contains_key(&cname)
                            || cname
                                .split_once("::")
                                .is_some_and(|(en, _)| checker.enum_defs.contains_key(en));
                        if is_ctor {
                            for arg in args {
                                collect_arg_borrows(
                                    checker,
                                    &arg.value,
                                    arg.span,
                                    branch_path,
                                    borrows,
                                );
                            }
                            return;
                        }
                    }
                    if let Some(bts) = checker.expr_borrows.get(&e.id) {
                        for bt in bts {
                            borrows.push(ArgBorrow {
                                target_id: bt.target_id,
                                root: "<call>".to_string(),
                                field_path: bt.field_path.clone(),
                                is_mut: bt.is_mut,
                                is_qreg: false,
                                index: None,
                                span,
                                branch_path: branch_path.to_vec(),
                            });
                        }
                    }
                    return;
                }
                ExprKind::FieldAccess { target, field } if field != "len" => {
                    let is_soa = checker
                        .node_types
                        .get(&e.id)
                        .is_some_and(|t| matches!(t, HirType::RefSlice { .. }))
                        || checker
                            .node_types
                            .get(&target.id)
                            .is_some_and(|t| checker.resolve_soa_for_field(t).is_some());
                    if is_soa {
                        if let Some(bt) = checker.extract_borrow_target(e) {
                            let root = checker
                                .root_var_name(target)
                                .unwrap_or_else(|| "<soa>".to_string());
                            borrows.push(ArgBorrow {
                                target_id: bt.target_id,
                                root,
                                field_path: bt.field_path,
                                is_mut: false,
                                is_qreg: false,
                                index: None,
                                span,
                                branch_path: branch_path.to_vec(),
                            });
                        }
                    } else if let Some(fb) = checker.lookup_expr_field_borrows(target) {
                        if let Some(field_bts) = fb.get(field) {
                            let root = checker
                                .root_var_name(target)
                                .unwrap_or_else(|| "<field>".to_string());
                            for bt in field_bts {
                                borrows.push(ArgBorrow {
                                    target_id: bt.target_id,
                                    root: root.clone(),
                                    field_path: bt.field_path.clone(),
                                    is_mut: bt.is_mut,
                                    is_qreg: false,
                                    index: None,
                                    span,
                                    branch_path: branch_path.to_vec(),
                                });
                            }
                        }
                    } else if checker.expr_type_can_hold_borrow(e.id) {
                        let mut bts = Vec::new();
                        checker.extract_all_borrow_targets(e, &mut bts);
                        let root = checker
                            .root_var_name(target)
                            .unwrap_or_else(|| "<field>".to_string());
                        for bt in bts {
                            borrows.push(ArgBorrow {
                                target_id: bt.target_id,
                                root: root.clone(),
                                field_path: bt.field_path,
                                is_mut: bt.is_mut,
                                is_qreg: false,
                                index: None,
                                span,
                                branch_path: branch_path.to_vec(),
                            });
                        }
                    }
                    return;
                }
                ExprKind::Unary {
                    op: UnaryOp::RefMut | UnaryOp::Ref,
                    expr: inner,
                } => {
                    let is_mut = matches!(
                        e.kind,
                        ExprKind::Unary {
                            op: UnaryOp::RefMut,
                            ..
                        }
                    );
                    match &inner.kind {
                        ExprKind::Index { target, indices } if indices.len() == 1 => {
                            if let Some(root) = checker.root_var_name(target) {
                                if let Some(b) = checker.lookup_var(&root) {
                                    let is_qreg = matches!(b.ty, HirType::QReg { .. });
                                    let tid = b
                                        .is_borrow_of
                                        .as_ref()
                                        .map(|bt| bt.target_id)
                                        .unwrap_or(b.decl_id);
                                    let fpath = checker.extract_field_path(target);
                                    let idx = match &indices[0].kind {
                                        ExprKind::Literal(Literal::Int { value, .. }) => {
                                            ArgIndex::Const(*value, indices[0].id)
                                        }
                                        _ => ArgIndex::Dyn(indices[0].id, indices[0].clone()),
                                    };
                                    borrows.push(ArgBorrow {
                                        target_id: tid,
                                        root,
                                        field_path: fpath,
                                        is_mut,
                                        is_qreg,
                                        index: Some(idx),
                                        span,
                                        branch_path: branch_path.to_vec(),
                                    });
                                }
                            }
                        }
                        _ => {
                            if let Some(bt) = checker.extract_borrow_target(e) {
                                let root = checker
                                    .root_var_name(inner)
                                    .unwrap_or_else(|| "<borrowed>".to_string());
                                let is_qreg = checker
                                    .root_var_name(inner)
                                    .and_then(|r| checker.lookup_var(&r))
                                    .is_some_and(|b| matches!(b.ty, HirType::QReg { .. }));
                                borrows.push(ArgBorrow {
                                    target_id: bt.target_id,
                                    root,
                                    field_path: bt.field_path,
                                    is_mut,
                                    is_qreg,
                                    index: None,
                                    span,
                                    branch_path: branch_path.to_vec(),
                                });
                            } else if let Some(root) = checker.root_var_name(inner) {
                                if let Some(b) = checker.lookup_var(&root) {
                                    let tid = b
                                        .is_borrow_of
                                        .as_ref()
                                        .map(|bt| bt.target_id)
                                        .unwrap_or(b.decl_id);
                                    let fpath = checker.extract_field_path(inner);
                                    borrows.push(ArgBorrow {
                                        target_id: tid,
                                        root,
                                        field_path: fpath,
                                        is_mut,
                                        is_qreg: matches!(b.ty, HirType::QReg { .. }),
                                        index: None,
                                        span,
                                        branch_path: branch_path.to_vec(),
                                    });
                                }
                            }
                        }
                    }
                }
                ExprKind::Path(p) if p.segments.len() == 1 => {
                    if let Some(b) = checker.lookup_var(&p.segments[0]) {
                        let mut emitted = false;
                        if let Some(bt) = &b.is_borrow_of {
                            borrows.push(ArgBorrow {
                                target_id: bt.target_id,
                                root: p.segments[0].clone(),
                                field_path: bt.field_path.clone(),
                                is_mut: bt.is_mut,
                                is_qreg: false,
                                index: None,
                                span,
                                branch_path: branch_path.to_vec(),
                            });
                            emitted = true;
                        }
                        for bt in &b.active_extra_borrows {
                            borrows.push(ArgBorrow {
                                target_id: bt.target_id,
                                root: p.segments[0].clone(),
                                field_path: bt.field_path.clone(),
                                is_mut: bt.is_mut,
                                is_qreg: false,
                                index: None,
                                span,
                                branch_path: branch_path.to_vec(),
                            });
                            emitted = true;
                        }
                        if !emitted
                            && matches!(
                                b.ty,
                                HirType::Ref { .. }
                                    | HirType::MutRef { .. }
                                    | HirType::RefSlice { .. }
                            )
                        {
                            borrows.push(ArgBorrow {
                                target_id: b.decl_id,
                                root: p.segments[0].clone(),
                                field_path: Vec::new(),
                                is_mut: matches!(
                                    b.ty,
                                    HirType::MutRef { .. } | HirType::RefSlice { is_mut: true, .. }
                                ),
                                is_qreg: false,
                                index: None,
                                span,
                                branch_path: branch_path.to_vec(),
                            });
                        }
                    }
                }
                _ => {}
            }
        }

        let mut borrows = Vec::new();
        for &(e, sp) in exprs {
            collect_arg_borrows(self, e, sp, &[], &mut borrows);
        }

        let mut dyn_all_checks = Vec::new();
        let mut dyn_qreg_checks = Vec::new();
        for i in 0..borrows.len() {
            for j in (i + 1)..borrows.len() {
                let a = &borrows[i];
                let b = &borrows[j];
                if branches_mutually_exclusive(&a.branch_path, &b.branch_path) {
                    continue;
                }
                if a.target_id != b.target_id || (!a.is_mut && !b.is_mut) {
                    continue;
                }
                if !field_paths_overlap(&a.field_path, &b.field_path) {
                    continue;
                }
                let place_label = if a.field_path.is_empty() {
                    a.root.clone()
                } else {
                    format!("{}.{}", a.root, a.field_path.join("."))
                };
                match (&a.index, &b.index) {
                    (Some(ArgIndex::Const(ci, _)), Some(ArgIndex::Const(cj, _)))
                        if a.field_path == b.field_path =>
                    {
                        if ci == cj {
                            self.diag(
                                "E_BORROW_ALIAS",
                                format!(
                                    "conflicting borrows of `{place_label}[{ci}]` in {context}"
                                ),
                                b.span,
                                Some(host_id),
                            );
                        }
                    }
                    (Some(ArgIndex::Dyn(di, ei)), Some(ArgIndex::Dyn(dj, ej)))
                        if a.field_path == b.field_path =>
                    {
                        if expr_structurally_eq(ei, ej) {
                            self.diag(
                                "E_BORROW_ALIAS",
                                format!(
                                    "conflicting borrows of `{place_label}` at identical index in {context}"
                                ),
                                b.span,
                                Some(host_id),
                            );
                        } else if context == "call" {
                            dyn_all_checks.push((*di, *dj));
                            if a.is_qreg || b.is_qreg {
                                dyn_qreg_checks.push((*di, *dj));
                            }
                        } else {
                            self.diag(
                                "E_BORROW_ALIAS",
                                format!(
                                    "potentially aliasing indexed borrows of `{place_label}` in {context}"
                                ),
                                b.span,
                                Some(host_id),
                            );
                        }
                    }
                    (Some(ArgIndex::Const(_, ci_id)), Some(ArgIndex::Dyn(dj, _)))
                    | (Some(ArgIndex::Dyn(dj, _)), Some(ArgIndex::Const(_, ci_id)))
                        if a.field_path == b.field_path =>
                    {
                        if context == "call" {
                            dyn_all_checks.push((*ci_id, *dj));
                            if a.is_qreg || b.is_qreg {
                                dyn_qreg_checks.push((*ci_id, *dj));
                            }
                        } else {
                            self.diag(
                                "E_BORROW_ALIAS",
                                format!(
                                    "potentially aliasing indexed borrows of `{place_label}` in {context}"
                                ),
                                b.span,
                                Some(host_id),
                            );
                        }
                    }
                    _ => {
                        self.diag(
                            "E_BORROW_ALIAS",
                            format!(
                                "conflicting mutable/shared borrows of `{place_label}` in {context}"
                            ),
                            b.span,
                            Some(host_id),
                        );
                    }
                }
            }
        }
        if !dyn_all_checks.is_empty() {
            self.dynamic_disjoint_checks.insert(host_id, dyn_all_checks);
        }
        if !dyn_qreg_checks.is_empty() {
            self.dynamic_qreg_checks.insert(host_id, dyn_qreg_checks);
        }
    }

    fn check_closure(
        &mut self,
        closure_id: NodeId,
        span: Span,
        params: &[ClosureParam],
        body: &Expr,
    ) -> (HirType, u16) {
        let mut bound_names: HashSet<String> = params.iter().map(|p| p.name.clone()).collect();
        let mut free_vars = Vec::new();
        self.collect_free_vars(body, &mut bound_names, &mut free_vars);

        let mut captured = Vec::new();
        let mut closure_mode = Mode::Copy;
        let mut min_region: Option<RegionId> = None;
        let mut captured_bindings_for_body = Vec::new();
        let mut outer_moves = Vec::new();
        let mut closure_borrows = Vec::new();

        for (name, ref_span) in free_vars {
            if let Some(b) = self.lookup_var(&name).cloned() {
                if let Some(bt) = &b.is_borrow_of {
                    if !closure_borrows.contains(bt) {
                        closure_borrows.push(bt.clone());
                    }
                }
                for bt in &b.active_extra_borrows {
                    if !closure_borrows.contains(bt) {
                        closure_borrows.push(bt.clone());
                    }
                }
                if b.is_borrow_of.is_none()
                    && b.active_extra_borrows.is_empty()
                    && matches!(
                        b.ty,
                        HirType::Ref { .. }
                            | HirType::MutRef { .. }
                            | HirType::RefSlice { .. }
                    )
                {
                    let bt = BorrowTarget {
                        target_id: b.decl_id,
                        is_mut: matches!(
                            b.ty,
                            HirType::MutRef { .. } | HirType::RefSlice { is_mut: true, .. }
                        ),
                        field_path: Vec::new(),
                        ancestors: Vec::new(),
                    };
                    if !closure_borrows.contains(&bt) {
                        closure_borrows.push(bt);
                    }
                }
                if b.state != BindingState::Owned || !b.moved_fields.is_empty() {
                    self.diag(
                        "E_USE_AFTER_MOVE",
                        if !b.moved_fields.is_empty() {
                            format!("closure captures partially-moved binding `{}`", name)
                        } else {
                            format!("closure captures moved binding `{}`", name)
                        },
                        ref_span,
                        Some(closure_id),
                    );
                }
                let r_bound = b.val_region.or_else(|| b.ty.region_bound()).or(if b.region_id > 0 {
                    Some(b.region_id)
                } else {
                    None
                });
                if let Some(r) = r_bound {
                    min_region = Some(min_region.map_or(r, |mr| mr.max(r)));
                }
                let cap_mode = match b.mode {
                    Mode::Lin => {
                        outer_moves.push(name.clone());
                        Mode::Lin
                    }
                    Mode::Aff => {
                        // Capturing moved aff (or &mut) yields an `aff` closure (NEVER `lin`).
                        if !matches!(b.ty, HirType::Ref { .. }) {
                            outer_moves.push(name.clone());
                        }
                        Mode::Aff
                    }
                    Mode::Copy => {
                        if r_bound.is_some() {
                            Mode::Aff
                        } else {
                            Mode::Copy
                        }
                    }
                };
                closure_mode = mode_sup(closure_mode, cap_mode);
                captured.push((b.decl_id, name.clone(), cap_mode));
                captured_bindings_for_body.push(b);
            }
        }

        self.push_scope(ScopeKind::Block, self.current_region());
        for cb in &captured_bindings_for_body {
            self.bind_var(
                cb.decl_id,
                cb.name.clone(),
                cb.ty.clone(),
                cb.is_mut,
                cb.val_region,
                span,
            );
        }
        let mut param_tys = Vec::new();
        for p in params {
            let pt = self.fresh_infer();
            self.record_node(p.id, pt.clone(), effect::PURE);
            self.bind_var(p.id, p.name.clone(), pt.clone(), false, None, p.span);
            param_tys.push(pt);
        }
        let prev_fn_ret = self.current_fn_ret.take();
        let (ret_ty, b_eff) = self.check_expr_with_mode(body, true);
        self.current_fn_ret = prev_fn_ret;
        let exit = self.pop_scope(span);
        self.scope_exits.insert(closure_id, exit);

        for name in outer_moves {
            if let Some(vm) = self.lookup_var_mut(&name) {
                vm.state = BindingState::Moved;
            }
        }

        let resolved_params: Vec<HirType> = param_tys
            .iter()
            .zip(params.iter())
            .map(|(pt, p)| {
                let rt = self.resolve_infer(pt);
                self.record_node(p.id, rt.clone(), effect::PURE);
                rt
            })
            .collect();
        let resolved_ret = self.resolve_infer(&ret_ty);

        let capture_bytes: usize = captured_bindings_for_body
            .iter()
            .map(|cb| self.type_size_bytes(&self.resolve_infer(&cb.ty)))
            .sum();
        let mut extra_eff = 0u16;
        if closure_mode == Mode::Copy && capture_bytes > 64 && min_region.is_none() {
            let active_reg = self.current_region();
            if active_reg == 0 {
                self.diag(
                    "E_HIDDEN_ALLOC",
                    format!(
                        "Copy closure capture ({} bytes) exceeds 64-byte inline limit outside an explicit `region`",
                        capture_bytes
                    ),
                    span,
                    Some(closure_id),
                );
            } else {
                min_region = Some(active_reg);
                extra_eff |= effect::REGION_ALLOC;
            }
        }
        if let Some(rid) = min_region {
            self.node_regions.insert(closure_id, rid);
        }

        if !closure_borrows.is_empty() {
            self.closure_captured_borrows.insert(closure_id, closure_borrows);
        }
        self.closure_captures.insert(
            closure_id,
            ClosureCaptureInfo {
                captured,
                closure_mode,
                region_bound: min_region,
            },
        );
        let fn_ty = HirType::Fn {
            region: min_region,
            mode: closure_mode,
            params: resolved_params,
            ret: Box::new(resolved_ret),
        };
        let eff = b_eff | extra_eff;
        self.record_node(closure_id, fn_ty.clone(), eff);
        (fn_ty, eff)
    }

    fn type_size_bytes(&self, ty: &HirType) -> usize {
        match ty {
            HirType::Unit | HirType::Never => 0,
            HirType::Bool | HirType::Bit1 | HirType::Trit2 => 1,
            HirType::Char => 4,
            HirType::Int(bits) | HirType::UInt(bits) | HirType::Float(bits) => {
                (*bits as usize).div_ceil(8).max(1)
            }
            HirType::Ptr { .. }
            | HirType::Fn { .. }
            | HirType::QBit
            | HirType::QReg { .. }
            | HirType::Named(_)
            | HirType::Infer(_)
            | HirType::TypeParam { .. } => 8,
            HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => {
                if matches!(inner.as_ref(), HirType::Slice { .. }) {
                    16
                } else {
                    8
                }
            }
            HirType::Str
            | HirType::Slice { .. }
            | HirType::RefSlice { .. }
            | HirType::Tensor { .. }
            | HirType::Mps { .. }
            | HirType::Range { .. } => 16,
            HirType::Array { elem, len } => {
                self.type_size_bytes(elem) * (len.unwrap_or(1) as usize)
            }
            HirType::Tuple(ts) => {
                let mut offset = 0usize;
                let mut max_align = 1usize;
                for t in ts {
                    let sz = self.type_size_bytes(t);
                    let align = sz.clamp(1, 8);
                    max_align = max_align.max(align);
                    offset = (offset + align - 1) & !(align - 1);
                    offset += sz;
                }
                (offset + max_align - 1) & !(max_align - 1)
            }
            HirType::Struct { fields, .. } => {
                let mut offset = 0usize;
                let mut max_align = 1usize;
                for (_, t, _) in fields {
                    let sz = self.type_size_bytes(t);
                    let align = sz.clamp(1, 8);
                    max_align = max_align.max(align);
                    offset = (offset + align - 1) & !(align - 1);
                    offset += sz;
                }
                (offset + max_align - 1) & !(max_align - 1)
            }
            HirType::SoaTable { fields, .. } => 8 + fields.len() * 8,
            HirType::Enum { variants, .. } => {
                let payload_max = variants
                    .iter()
                    .map(|(_, ps)| ps.iter().map(|p| self.type_size_bytes(p)).sum::<usize>())
                    .max()
                    .unwrap_or(0);
                8 + payload_max
            }
        }
    }

    fn collect_free_vars(
        &self,
        expr: &Expr,
        bound: &mut HashSet<String>,
        out: &mut Vec<(String, Span)>,
    ) {
        match &expr.kind {
            ExprKind::Path(p) if p.segments.len() == 1 => {
                let n = &p.segments[0];
                if !bound.contains(n)
                    && !self.fns.contains_key(n)
                    && !self.consts.contains_key(n)
                    && !out.iter().any(|(existing, _)| existing == n)
                {
                    if self.lookup_var(n).is_some() {
                        out.push((n.clone(), expr.span));
                    }
                }
            }
            ExprKind::Tuple(es) | ExprKind::Array(es) => {
                for e in es {
                    self.collect_free_vars(e, bound, out);
                }
            }
            ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
                self.collect_free_vars_block(b, bound, out);
            }
            ExprKind::Alloc { size, .. } => self.collect_free_vars(size, bound, out),
            ExprKind::TensorNew { dims, args, .. } => {
                for d in dims {
                    self.collect_free_vars(d, bound, out);
                }
                for a in args {
                    self.collect_free_vars(&a.value, bound, out);
                }
            }
            ExprKind::MpsNew {
                length, chi, args, ..
            } => {
                self.collect_free_vars(length, bound, out);
                self.collect_free_vars(chi, bound, out);
                for a in args {
                    self.collect_free_vars(&a.value, bound, out);
                }
            }
            ExprKind::TensorContract { terms, .. } => {
                for t in terms {
                    if !bound.contains(&t.tensor) && self.lookup_var(&t.tensor).is_some() {
                        if !out.iter().any(|(e, _)| e == &t.tensor) {
                            out.push((t.tensor.clone(), t.span));
                        }
                    }
                }
            }
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Cast { expr: inner, .. }
            | ExprKind::FieldAccess { target: inner, .. } => {
                self.collect_free_vars(inner, bound, out);
            }
            ExprKind::Binary { lhs, rhs, .. } | ExprKind::Range { start: lhs, end: rhs, .. } => {
                self.collect_free_vars(lhs, bound, out);
                self.collect_free_vars(rhs, bound, out);
            }
            ExprKind::Index { target, indices } => {
                self.collect_free_vars(target, bound, out);
                for idx in indices {
                    self.collect_free_vars(idx, bound, out);
                }
            }
            ExprKind::Call { callee, args, .. } => {
                self.collect_free_vars(callee, bound, out);
                for a in args {
                    self.collect_free_vars(&a.value, bound, out);
                }
            }
            ExprKind::If { .. } => {
                let mut cur = expr;
                while let ExprKind::If {
                    cond,
                    then_block,
                    else_branch,
                } = &cur.kind
                {
                    self.collect_free_vars(cond, bound, out);
                    self.collect_free_vars_block(then_block, bound, out);
                    match else_branch {
                        Some(ElseBranch::Block(b)) => {
                            self.collect_free_vars_block(b, bound, out);
                            break;
                        }
                        Some(ElseBranch::If(e)) => {
                            cur = e;
                        }
                        None => break,
                    }
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.collect_free_vars(scrutinee, bound, out);
                for arm in arms {
                    let mut inner_bound = bound.clone();
                    self.bind_pattern_names(&arm.pattern, &mut inner_bound);
                    self.collect_free_vars(&arm.body, &mut inner_bound, out);
                }
            }
            ExprKind::ParReduce {
                init,
                var,
                iter,
                body,
                ..
            } => {
                self.collect_free_vars(init, bound, out);
                self.collect_free_vars(iter, bound, out);
                let mut inner_bound = bound.clone();
                inner_bound.insert(var.clone());
                self.collect_free_vars_block(body, &mut inner_bound, out);
            }
            ExprKind::Closure { params, body, .. } => {
                let mut inner_bound = bound.clone();
                for p in params {
                    inner_bound.insert(p.name.clone());
                }
                self.collect_free_vars(body, &mut inner_bound, out);
            }
            _ => {}
        }
    }


    fn collect_free_vars_block(
        &self,
        blk: &Block,
        bound: &mut HashSet<String>,
        out: &mut Vec<(String, Span)>,
    ) {
        let mut local_bound = bound.clone();
        for s in &blk.stmts {
            match s {
                Stmt::Tail(ts) => self.collect_free_vars_tail(ts, &mut local_bound, out),
                Stmt::ParBlock { body, .. } | Stmt::Unsafe { body, .. } => {
                    self.collect_free_vars_block(body, &mut local_bound, out);
                }
                Stmt::ParFor { var, iter, body, .. } | Stmt::For { var, iter, body, .. } => {
                    self.collect_free_vars(iter, &mut local_bound, out);
                    let mut inner = local_bound.clone();
                    inner.insert(var.clone());
                    self.collect_free_vars_block(body, &mut inner, out);
                }
                Stmt::While { cond, body, .. } => {
                    self.collect_free_vars(cond, &mut local_bound, out);
                    self.collect_free_vars_block(body, &mut local_bound, out);
                }
            }
        }
        if let Some(tail) = &blk.tail {
            self.collect_free_vars_tail(tail, &mut local_bound, out);
        }
    }

    fn collect_free_vars_tail(
        &self,
        ts: &TailStmt,
        bound: &mut HashSet<String>,
        out: &mut Vec<(String, Span)>,
    ) {
        match ts {
            TailStmt::Let { pattern, init, .. } => {
                self.collect_free_vars(init, bound, out);
                self.bind_pattern_names(pattern, bound);
            }
            TailStmt::Assign { lhs, rhs, .. } => {
                self.collect_free_vars(lhs, bound, out);
                self.collect_free_vars(rhs, bound, out);
            }
            TailStmt::Return { value: Some(v), .. } | TailStmt::Break { value: Some(v), .. } => {
                self.collect_free_vars(v, bound, out);
            }
            TailStmt::Invariant { cond, .. } | TailStmt::Assert { cond, .. } => {
                self.collect_free_vars(cond, bound, out);
            }
            TailStmt::Expr(e) => self.collect_free_vars(e, bound, out),
            _ => {}
        }
    }


    fn bind_pattern_names(&self, pat: &Pattern, bound: &mut HashSet<String>) {
        match &pat.kind {
            PatternKind::Path(p) if p.segments.len() == 1 => {
                bound.insert(p.segments[0].clone());
            }
            PatternKind::Tuple(ps) | PatternKind::VariantTuple { patterns: ps, .. } => {
                for p in ps {
                    self.bind_pattern_names(p, bound);
                }
            }
            _ => {}
        }
    }


    fn resolve_expr_place_type(&self, expr: &Expr) -> Option<HirType> {
        match &expr.kind {
            ExprKind::Path(p) if p.segments.len() == 1 => {
                self.lookup_var(&p.segments[0]).map(|b| self.resolve_infer(&b.ty))
            }
            ExprKind::Unary {
                op: UnaryOp::Ref | UnaryOp::RefMut | UnaryOp::Deref,
                expr: inner,
            } => {
                let inner_ty = self.resolve_expr_place_type(inner)?;
                match &expr.kind {
                    ExprKind::Unary { op: UnaryOp::Deref, .. } => match inner_ty {
                        HirType::Ref { inner, .. }
                        | HirType::MutRef { inner, .. }
                        | HirType::Ptr { inner, .. } => Some(self.resolve_infer(&inner)),
                        other => Some(other),
                    },
                    _ => Some(inner_ty),
                }
            }
            ExprKind::FieldAccess { target, field } => {
                let tty = self.resolve_expr_place_type(target)?;
                if let Some((_, fields, reg)) = self.resolve_soa_for_field(&tty) {
                    if field == "len" {
                        Some(HirType::UInt(64))
                    } else {
                        fields.iter().find(|(n, _, _, _)| n == field).map(|(_, t, _, _)| {
                            HirType::RefSlice {
                                elem: Box::new(t.clone()),
                                region: reg,
                                table_id: None,
                                col: field.clone(),
                                is_mut: false,
                            }
                        })
                    }
                } else if field == "len" && self.resolve_slice_or_array_for_len(&tty) {
                    Some(HirType::UInt(64))
                } else if let Some((_, fields)) = self.resolve_struct_for_field(&tty) {
                    fields
                        .iter()
                        .find(|(n, _, _)| n == field)
                        .map(|(_, t, _)| self.resolve_infer(t))
                } else {
                    None
                }
            }
            ExprKind::Index { target, .. } => {
                let tty = self.resolve_expr_place_type(target)?;
                match tty {
                    HirType::Slice { elem }
                    | HirType::RefSlice { elem, .. }
                    | HirType::Array { elem, .. }
                    | HirType::Tensor { elem, .. } => Some(self.resolve_infer(&elem)),
                    HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => match *inner {
                        HirType::Slice { elem }
                        | HirType::RefSlice { elem, .. }
                        | HirType::Array { elem, .. }
                        | HirType::Tensor { elem, .. } => Some(self.resolve_infer(&elem)),
                        other => Some(self.resolve_infer(&other)),
                    },
                    _ => None,
                }
            }
            ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
                if let Some(tail) = &b.tail {
                    if let TailStmt::Expr(e) = tail.as_ref() {
                        return self.resolve_expr_place_type(e);
                    }
                } else if let Some(Stmt::Tail(TailStmt::Expr(e))) = b.stmts.last() {
                    return self.resolve_expr_place_type(e);
                }
                None
            }
            _ => self.node_types.get(&expr.id).map(|t| self.resolve_infer(t)),
        }
    }

    /// Checks `par block` branches for cross-statement write/write or read/write aliasing.
    fn check_par_block_body(&mut self, body: &Block) {
        self.check_par_impure_calls(body);
        let mut branch_accesses: Vec<(HashSet<String>, HashSet<String>, Span)> = Vec::new();
        let mut locals = HashSet::new();
        let mut outer_aliases: HashMap<String, Vec<(String, Vec<Expr>)>> = HashMap::new();
        for s in &body.stmts {
            let mut writes = HashMap::new();
            let mut reads = HashMap::new();
            let mut inner_bounds = ParIndexEnv::default();
            let mut slocals = locals.clone();
            let mut salias = outer_aliases.clone();
            let mut par_shadowed = false;
            let mut shadowed_names = HashSet::new();
            match s {
                Stmt::Tail(ts) => {
                    self.collect_par_accesses_tail(
                        "",
                        &mut par_shadowed,
                        &mut shadowed_names,
                        ts,
                        &mut slocals,
                        &mut inner_bounds,
                        &mut salias,
                        &mut writes,
                        &mut reads,
                    );
                    if let TailStmt::Let { pattern, init, .. } = ts {
                        let aliases = self.resolve_par_alias_targets(init, &locals, &outer_aliases);
                        self.bind_pattern_names(pattern, &mut locals);
                        if !aliases.is_empty() {
                            let mut names = HashSet::new();
                            self.bind_pattern_names(pattern, &mut names);
                            for nm in names {
                                outer_aliases.insert(nm, aliases.clone());
                            }
                        }
                    }
                }
                Stmt::ParBlock { body: b, .. } | Stmt::Unsafe { body: b, .. } => {
                    self.collect_par_accesses_block(
                        "",
                        false,
                        b,
                        &mut slocals,
                        &mut inner_bounds,
                        &mut salias,
                        &mut writes,
                        &mut reads,
                    );
                }
                Stmt::ParFor { var, iter, body: b, .. } | Stmt::For { var, iter, body: b, .. } => {
                    self.collect_par_accesses_expr(
                        "",
                        false,
                        iter,
                        &mut slocals,
                        &mut inner_bounds,
                        &mut salias,
                        &mut writes,
                        &mut reads,
                    );
                    let mut l = slocals.clone();
                    l.insert(var.clone());
                    self.collect_par_accesses_block(
                        "",
                        false,
                        b,
                        &mut l,
                        &mut inner_bounds,
                        &mut salias,
                        &mut writes,
                        &mut reads,
                    );
                }
                Stmt::While { cond, body: b, .. } => {
                    self.collect_par_accesses_expr(
                        "",
                        false,
                        cond,
                        &mut slocals,
                        &mut inner_bounds,
                        &mut salias,
                        &mut writes,
                        &mut reads,
                    );
                    self.collect_par_accesses_block(
                        "",
                        false,
                        b,
                        &mut slocals,
                        &mut inner_bounds,
                        &mut salias,
                        &mut writes,
                        &mut reads,
                    );
                }
            }
            let wset: HashSet<String> = writes.keys().cloned().collect();
            let rset: HashSet<String> = reads.keys().cloned().collect();
            branch_accesses.push((wset, rset, body.span));
        }
        if let Some(tail) = &body.tail {
            let mut writes = HashMap::new();
            let mut reads = HashMap::new();
            let mut inner_bounds = ParIndexEnv::default();
            let mut slocals = locals.clone();
            let mut salias = outer_aliases;
            let mut par_shadowed = false;
            let mut shadowed_names = HashSet::new();
            self.collect_par_accesses_tail(
                "",
                &mut par_shadowed,
                &mut shadowed_names,
                tail,
                &mut slocals,
                &mut inner_bounds,
                &mut salias,
                &mut writes,
                &mut reads,
            );
            let wset: HashSet<String> = writes.keys().cloned().collect();
            let rset: HashSet<String> = reads.keys().cloned().collect();
            branch_accesses.push((wset, rset, body.span));
        }

        for i in 0..branch_accesses.len() {
            for j in (i + 1)..branch_accesses.len() {
                let (wi, ri, sp) = &branch_accesses[i];
                let (wj, rj, _) = &branch_accesses[j];
                for v in wi {
                    if wj.iter().any(|u| par_keys_conflict(v, u))
                        || rj.iter().any(|u| par_keys_conflict(v, u))
                    {
                        self.diag(
                            "E_PAR_ALIAS",
                            format!("parallel block has conflicting accesses to `{v}`"),
                            *sp,
                            Some(body.id),
                        );
                    }
                }
                for v in wj {
                    if ri.iter().any(|u| par_keys_conflict(v, u))
                        && !wi.iter().any(|u| par_keys_conflict(v, u))
                    {
                        self.diag(
                            "E_PAR_ALIAS",
                            format!("parallel block has conflicting read/write accesses to `{v}`"),
                            *sp,
                            Some(body.id),
                        );
                    }
                }
            }
        }
    }

    fn format_par_borrow_key(bt: &BorrowTarget) -> String {
        if bt.field_path.is_empty() {
            format!("id:{}", bt.target_id.0)
        } else {
            format!("id:{}.{}", bt.target_id.0, bt.field_path.join("."))
        }
    }

    fn par_alias_targets_from_outer_var(&self, name: &str) -> Vec<(String, Vec<Expr>)> {
        if let Some(b) = self.lookup_var(name) {
            let mut out = Vec::new();
            if let Some(bt) = &b.is_borrow_of {
                out.push((Self::format_par_borrow_key(bt), Vec::new()));
            }
            for bt in &b.active_extra_borrows {
                let k = Self::format_par_borrow_key(bt);
                if !out.iter().any(|(ek, _)| ek == &k) {
                    out.push((k, Vec::new()));
                }
            }
            if out.is_empty() {
                out.push((format!("id:{}", b.decl_id.0), Vec::new()));
            }
            out
        } else if self.consts.contains_key(name) {
            Vec::new()
        } else {
            vec![(format!("name:{name}"), Vec::new())]
        }
    }

    fn resolve_par_alias_targets(
        &self,
        expr: &Expr,
        locals: &HashSet<String>,
        local_aliases: &HashMap<String, Vec<(String, Vec<Expr>)>>,
    ) -> Vec<(String, Vec<Expr>)> {
        match &expr.kind {
            ExprKind::Unary {
                op: UnaryOp::Ref | UnaryOp::RefMut | UnaryOp::Deref,
                expr: inner,
            }
            | ExprKind::Cast { expr: inner, .. } => {
                self.resolve_par_alias_targets(inner, locals, local_aliases)
            }
            ExprKind::Path(p) if p.segments.len() == 1 => {
                let name = &p.segments[0];
                if let Some(aliases) = local_aliases.get(name) {
                    aliases.clone()
                } else if !locals.contains(name) {
                    self.par_alias_targets_from_outer_var(name)
                } else {
                    Vec::new()
                }
            }
            ExprKind::Index { target, indices } => {
                self.resolve_par_alias_targets(target, locals, local_aliases)
                    .into_iter()
                    .map(|(buf, base_idx)| {
                        if base_idx.is_empty() {
                            (buf, indices.clone())
                        } else {
                            (buf, base_idx)
                        }
                    })
                    .collect()
            }
            ExprKind::FieldAccess { target, field } => {
                let target_ty = self.resolve_expr_place_type(target);
                if field == "len" {
                    let is_len_meta = target_ty.as_ref().is_some_and(|tty| {
                        self.resolve_soa_for_field(tty).is_some()
                            || self.resolve_slice_or_array_for_len(tty)
                    });
                    if is_len_meta {
                        return Vec::new();
                    }
                }
                let is_soa_target = target_ty
                    .as_ref()
                    .is_some_and(|tty| self.resolve_soa_for_field(tty).is_some());
                if !is_soa_target {
                    if let ExprKind::Path(p) = &target.kind {
                        if p.segments.len() == 1 && !locals.contains(&p.segments[0]) {
                            if let Some(b) = self.lookup_var(&p.segments[0]) {
                                if let Some(field_bts) = b.field_borrows.get(field) {
                                    if !field_bts.is_empty() {
                                        return field_bts
                                            .iter()
                                            .map(|bt| (Self::format_par_borrow_key(bt), Vec::new()))
                                            .collect();
                                    }
                                }
                            }
                        }
                    }
                }
                let base_targets = self.resolve_par_alias_targets(target, locals, local_aliases);
                if base_targets.is_empty() {
                    return Vec::new();
                }
                let can_split_field = match target_ty.as_ref() {
                    Some(tty) if self.resolve_soa_for_field(tty).is_some() => true,
                    Some(tty) => {
                        if let Some((_, fields)) = self.resolve_struct_for_field(tty) {
                            fields
                                .iter()
                                .find(|(n, _, _)| n == field)
                                .is_some_and(|(_, ft, _)| {
                                    !matches!(self.resolve_infer(ft), HirType::Ptr { .. })
                                })
                        } else {
                            false
                        }
                    }
                    None => false,
                };
                base_targets
                    .into_iter()
                    .map(|(buf, base_idx)| {
                        if can_split_field && base_idx.is_empty() {
                            (format!("{buf}.{field}"), Vec::new())
                        } else {
                            (buf, base_idx)
                        }
                    })
                    .collect()
            }
            ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
                let mut blk_locals = locals.clone();
                let mut blk_aliases = local_aliases.clone();
                for s in &b.stmts {
                    match s {
                        Stmt::Tail(TailStmt::Let { pattern, init, .. }) => {
                            let a = self.resolve_par_alias_targets(init, &blk_locals, &blk_aliases);
                            self.bind_pattern_names(pattern, &mut blk_locals);
                            let mut names = HashSet::new();
                            self.bind_pattern_names(pattern, &mut names);
                            for nm in names {
                                if a.is_empty() {
                                    blk_aliases.remove(&nm);
                                } else {
                                    blk_aliases.insert(nm, a.clone());
                                }
                            }
                        }
                        Stmt::Tail(TailStmt::Assign { lhs, rhs, .. }) => {
                            if let ExprKind::Path(p) = &lhs.kind {
                                if p.segments.len() == 1 && blk_locals.contains(&p.segments[0]) {
                                    let a = self.resolve_par_alias_targets(rhs, &blk_locals, &blk_aliases);
                                    if !a.is_empty() {
                                        blk_aliases
                                            .entry(p.segments[0].clone())
                                            .or_default()
                                            .extend(a);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(tail) = &b.tail {
                    if let TailStmt::Expr(e) = tail.as_ref() {
                        return self.resolve_par_alias_targets(e, &blk_locals, &blk_aliases);
                    }
                } else if let Some(Stmt::Tail(TailStmt::Expr(e))) = b.stmts.last() {
                    return self.resolve_par_alias_targets(e, &blk_locals, &blk_aliases);
                }
                Vec::new()
            }
            ExprKind::If { .. } => {
                let mut out = Vec::new();
                let mut cur = expr;
                while let ExprKind::If {
                    then_block,
                    else_branch,
                    ..
                } = &cur.kind
                {
                    let then_expr = Expr {
                        id: then_block.id,
                        span: then_block.span,
                        kind: ExprKind::Block(then_block.clone()),
                    };
                    out.extend(self.resolve_par_alias_targets(&then_expr, locals, local_aliases));
                    match else_branch {
                        Some(ElseBranch::Block(b)) => {
                            let eb_expr = Expr {
                                id: b.id,
                                span: b.span,
                                kind: ExprKind::Block(b.clone()),
                            };
                            out.extend(self.resolve_par_alias_targets(
                                &eb_expr,
                                locals,
                                local_aliases,
                            ));
                            break;
                        }
                        Some(ElseBranch::If(ie)) => {
                            cur = ie;
                        }
                        None => break,
                    }
                }
                out
            }
            ExprKind::Match { arms, .. } => {
                let mut out = Vec::new();
                for arm in arms {
                    let mut al = locals.clone();
                    self.bind_pattern_names(&arm.pattern, &mut al);
                    out.extend(self.resolve_par_alias_targets(&arm.body, &al, local_aliases));
                }
                out
            }
            ExprKind::Call { callee, args, .. } => {
                if let ExprKind::FieldAccess { target, field } = &callee.kind {
                    if field == "as_flat" || field == "as_flat_mut" {
                        return self.resolve_par_alias_targets(target, locals, local_aliases);
                    }
                }
                // Helper call returning a reference/slice/ptr/aggregate may alias any buffer passed in args!
                    if let ExprKind::Path(p) = &callee.kind {
                        let cname = p.as_joined();
                        if let Some(fi) = self.fns.get(&cname) {
                            let ret_may_alias = !fi.ret_type.is_scalar()
                                || matches!(
                                    fi.ret_type,
                                    HirType::Ptr { .. }
                                        | HirType::Ref { .. }
                                        | HirType::MutRef { .. }
                                        | HirType::RefSlice { .. }
                                        | HirType::Slice { .. }
                                );
                            if ret_may_alias {
                                let mut out = Vec::new();
                                if !fi.ret_region_from_params.is_empty() {
                                    for &idx in &fi.ret_region_from_params {
                                        if let Some(arg) = args.get(idx) {
                                            out.extend(self.resolve_par_alias_targets(
                                                &arg.value,
                                                locals,
                                                local_aliases,
                                            ));
                                        }
                                    }
                                } else {
                                    for arg in args {
                                        out.extend(self.resolve_par_alias_targets(
                                            &arg.value,
                                            locals,
                                            local_aliases,
                                        ));
                                    }
                                }
                                return out;
                            }
                        }
                        let is_ctor = self.struct_defs.contains_key(&cname)
                            || cname
                                .split_once("::")
                                .is_some_and(|(en, _)| self.enum_defs.contains_key(en));
                        if is_ctor {
                            let mut out = Vec::new();
                            for arg in args {
                                out.extend(self.resolve_par_alias_targets(
                                    &arg.value,
                                    locals,
                                    local_aliases,
                                ));
                            }
                            return out;
                        }
                    }
                    Vec::new()
                }
                ExprKind::Tuple(es) | ExprKind::Array(es) => {
                    let mut out = Vec::new();
                    for e in es {
                        out.extend(self.resolve_par_alias_targets(e, locals, local_aliases));
                    }
                    out
                }
                _ => Vec::new(),
        }
    }

    /// Checks `par for` / `par reduce` write-injectivity and no-cross-read-of-mutated-slice.
    fn check_par_loop_body(&mut self, par_var: &str, body: &Block) {
        self.check_par_impure_calls(body);
        let mut writes: HashMap<
            String,
            Vec<(
                Vec<Expr>,
                Span,
                NodeId,
                ParIndexEnv,
                HashSet<String>,
                bool,
            )>,
        > = HashMap::new();
        let mut reads: HashMap<
            String,
            Vec<(Vec<Expr>, Span, NodeId, bool, ParIndexEnv)>,
        > = HashMap::new();
        let mut inner_bounds = ParIndexEnv::default();
        let mut local_aliases: HashMap<String, Vec<(String, Vec<Expr>)>> = HashMap::new();
        let mut local_vars = HashSet::new();
        local_vars.insert(par_var.to_string());

        self.collect_par_accesses_block(
            par_var,
            false,
            body,
            &mut local_vars,
            &mut inner_bounds,
            &mut local_aliases,
            &mut writes,
            &mut reads,
        );

        for (buf, w_list) in &writes {
            let mut canonical_writes: Vec<(&Expr, bool, &ParIndexEnv, Option<ParPartition>)> =
                Vec::new();
            for (indices, span, nid, w_bounds, w_locals, w_par_shadowed) in w_list {
                if indices.is_empty() {
                    self.diag(
                        "E_PAR_ALIAS",
                        format!("parallel loop writes non-indexed outer variable `{}`", buf),
                        *span,
                        Some(*nid),
                    );
                    continue;
                }
                let part = self.extract_par_partition(
                    &indices[0],
                    par_var,
                    *w_par_shadowed,
                    &w_bounds.bounds,
                    w_locals,
                );
                if part.is_none() {
                    self.diag(
                        "E_PAR_ALIAS",
                        format!(
                            "parallel loop write to `{}` is not provably injective in loop variable `{}`",
                            buf, par_var
                        ),
                        *span,
                        Some(*nid),
                    );
                }
                if let Some((first, first_shadowed, _, first_part)) = canonical_writes.first() {
                    let same_partition = match (first_part, &part) {
                        (Some(p1), Some(p2)) => par_partition_eq(p1, p2),
                        _ => false,
                    };
                    if *first_shadowed
                        || *w_par_shadowed
                        || (!expr_structurally_eq(first, &indices[0]) && !same_partition)
                    {
                        self.diag(
                            "E_PAR_ALIAS",
                            format!(
                                "parallel loop writes `{}` at multiple distinct index expressions",
                                buf
                            ),
                            *span,
                            Some(*nid),
                        );
                    }
                }
                canonical_writes.push((&indices[0], *w_par_shadowed, w_bounds, part));
            }

            // Check that any reads conflicting with `buf` (exact column OR whole table!) are ONLY within the exact same disjoint partition!
            for (r_key, r_list) in &reads {
                if !par_keys_conflict(buf, r_key) {
                    continue;
                }
                for (r_indices, r_span, r_nid, r_par_shadowed, r_bounds) in r_list {
                    if r_indices.is_empty() {
                        self.diag(
                            "E_PAR_ALIAS",
                            format!(
                                "parallel loop reads/passes whole `{}` while mutating `{}`",
                                r_key, buf
                            ),
                            *r_span,
                            Some(*r_nid),
                        );
                        continue;
                    }
                    let r_part = if r_key == buf && !*r_par_shadowed {
                        self.extract_par_partition(
                            &r_indices[0],
                            par_var,
                            *r_par_shadowed,
                            &r_bounds.bounds,
                            &r_bounds.locals_snap,
                        )
                    } else {
                        None
                    };
                    let matches_write = r_key == buf
                        && !*r_par_shadowed
                        && canonical_writes.iter().any(|(w_idx, w_shadowed, w_bounds, w_part)| {
                            if *w_shadowed {
                                return false;
                            }
                            if expr_structurally_eq(w_idx, &r_indices[0])
                                && w_bounds.bounds.keys().all(|k| {
                                    match (w_bounds.bounds.get(k), r_bounds.bounds.get(k)) {
                                        (Some(Some(wb)), Some(Some(rb))) => {
                                            expr_structurally_eq(wb, rb)
                                        }
                                        (Some(None), Some(None)) => true,
                                        _ => false,
                                    }
                                })
                            {
                                return true;
                            }
                            match (w_part, &r_part) {
                                (Some(wp), Some(rp)) => par_partition_eq(wp, rp),
                                _ => false,
                            }
                        });
                    if !matches_write {
                        self.diag(
                            "E_PAR_ALIAS",
                            format!(
                                "parallel loop reads mutated buffer `{}` at cross-element index",
                                buf
                            ),
                            *r_span,
                            Some(*r_nid),
                        );
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_par_accesses_block(
        &self,
        par_var: &str,
        par_var_shadowed: bool,
        blk: &Block,
        locals: &mut HashSet<String>,
        inner_bounds: &mut ParIndexEnv,
        local_aliases: &mut HashMap<String, Vec<(String, Vec<Expr>)>>,
        writes: &mut HashMap<
            String,
            Vec<(
                Vec<Expr>,
                Span,
                NodeId,
                ParIndexEnv,
                HashSet<String>,
                bool,
            )>,
        >,
        reads: &mut HashMap<
            String,
            Vec<(Vec<Expr>, Span, NodeId, bool, ParIndexEnv)>,
        >,
    ) {
        let mut block_locals = locals.clone();
        let mut block_inner_bounds = inner_bounds.clone();
        let mut block_aliases = local_aliases.clone();
        let mut block_shadowed_names: HashSet<String> = HashSet::new();
        let mut block_par_shadowed = par_var_shadowed;
        for s in &blk.stmts {
            match s {
                Stmt::Tail(ts) => self.collect_par_accesses_tail(
                    par_var,
                    &mut block_par_shadowed,
                    &mut block_shadowed_names,
                    ts,
                    &mut block_locals,
                    &mut block_inner_bounds,
                    &mut block_aliases,
                    writes,
                    reads,
                ),
                Stmt::ParBlock { body, .. } | Stmt::Unsafe { body, .. } => {
                    self.collect_par_accesses_block(
                        par_var,
                        block_par_shadowed,
                        body,
                        &mut block_locals,
                        &mut block_inner_bounds,
                        &mut block_aliases,
                        writes,
                        reads,
                    );
                }
                Stmt::ParFor { var, iter, body, .. } | Stmt::For { var, iter, body, .. } => {
                    self.collect_par_accesses_expr(
                        par_var,
                        block_par_shadowed,
                        iter,
                        &mut block_locals,
                        &mut block_inner_bounds,
                        &mut block_aliases,
                        writes,
                        reads,
                    );
                    let upper = match &iter.kind {
                        ExprKind::Range {
                            inclusive: false,
                            start,
                            end,
                        } if matches!(start.kind, ExprKind::Literal(Literal::Int { .. })) => {
                            Some(expand_par_index_expr(end, &block_inner_bounds.defs, 0))
                        }
                        _ => None,
                    };
                    let mut inner_b = block_inner_bounds.clone();
                    inner_b.bounds.insert(var.clone(), upper);
                    inner_b.defs.remove(var);
                    let mut l = block_locals.clone();
                    l.insert(var.clone());
                    let mut inner_aliases = block_aliases.clone();
                    inner_aliases.remove(var);
                    let inner_par_shadowed = block_par_shadowed || var == par_var;
                    self.collect_par_accesses_block(
                        par_var,
                        inner_par_shadowed,
                        body,
                        &mut l,
                        &mut inner_b,
                        &mut inner_aliases,
                        writes,
                        reads,
                    );
                    // Propagate reassignments to non-shadowed block-local aliases out of loop body
                    for (k, v) in inner_aliases {
                        if k != *var && block_locals.contains(&k) {
                            let dst = block_aliases.entry(k).or_default();
                            for item in v {
                                if !dst.iter().any(|(eb, _)| eb == &item.0) {
                                    dst.push(item);
                                }
                            }
                        }
                    }
                }
                Stmt::While { cond, body, .. } => {
                    self.collect_par_accesses_expr(
                        par_var,
                        block_par_shadowed,
                        cond,
                        &mut block_locals,
                        &mut block_inner_bounds,
                        &mut block_aliases,
                        writes,
                        reads,
                    );
                    self.collect_par_accesses_block(
                        par_var,
                        block_par_shadowed,
                        body,
                        &mut block_locals,
                        &mut block_inner_bounds,
                        &mut block_aliases,
                        writes,
                        reads,
                    );
                }
            }
        }
        if let Some(tail) = &blk.tail {
            self.collect_par_accesses_tail(
                par_var,
                &mut block_par_shadowed,
                &mut block_shadowed_names,
                tail,
                &mut block_locals,
                &mut block_inner_bounds,
                &mut block_aliases,
                writes,
                reads,
            );
        }
        // Propagate reassignments to outer non-shadowed local variables (e.g. `if c { s = ents.px }`)
        for (k, v) in block_aliases {
            if locals.contains(&k) && !block_shadowed_names.contains(&k) {
                let dst = local_aliases.entry(k).or_default();
                for item in v {
                    if !dst.iter().any(|(eb, _)| eb == &item.0) {
                        dst.push(item);
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_par_accesses_tail(
        &self,
        par_var: &str,
        par_var_shadowed: &mut bool,
        block_shadowed_names: &mut HashSet<String>,
        ts: &TailStmt,
        locals: &mut HashSet<String>,
        inner_bounds: &mut ParIndexEnv,
        local_aliases: &mut HashMap<String, Vec<(String, Vec<Expr>)>>,
        writes: &mut HashMap<
            String,
            Vec<(
                Vec<Expr>,
                Span,
                NodeId,
                ParIndexEnv,
                HashSet<String>,
                bool,
            )>,
        >,
        reads: &mut HashMap<
            String,
            Vec<(Vec<Expr>, Span, NodeId, bool, ParIndexEnv)>,
        >,
    ) {
        match ts {
            TailStmt::Let {
                is_mut,
                pattern,
                init,
                ..
            } => {
                self.collect_par_accesses_expr(
                    par_var,
                    *par_var_shadowed,
                    init,
                    locals,
                    inner_bounds,
                    local_aliases,
                    writes,
                    reads,
                );
                let aliases = self.resolve_par_alias_targets(init, locals, local_aliases);
                let expanded_init = if !*is_mut && is_pure_par_index_arith(init) {
                    Some(expand_par_index_expr(init, &inner_bounds.defs, 0))
                } else {
                    None
                };
                self.bind_pattern_names(pattern, locals);
                let mut bound = HashSet::new();
                self.bind_pattern_names(pattern, &mut bound);
                for nm in &bound {
                    if nm == par_var {
                        *par_var_shadowed = true;
                    }
                    block_shadowed_names.insert(nm.clone());
                    inner_bounds.bounds.remove(nm);
                    inner_bounds.defs.remove(nm);
                    if aliases.is_empty() {
                        local_aliases.remove(nm);
                    } else {
                        local_aliases.insert(nm.clone(), aliases.clone());
                    }
                }
                if let (Some(def_e), PatternKind::Path(p)) = (expanded_init, &pattern.kind) {
                    if aliases.is_empty() && p.segments.len() == 1 {
                        inner_bounds.defs.insert(p.segments[0].clone(), def_e);
                    }
                }
            }
            TailStmt::Assign {
                lhs,
                op,
                rhs,
                span,
                id,
            } => {
                self.collect_par_accesses_expr(
                    par_var,
                    *par_var_shadowed,
                    rhs,
                    locals,
                    inner_bounds,
                    local_aliases,
                    writes,
                    reads,
                );
                match &lhs.kind {
                    ExprKind::Index { target, indices } => {
                        let targets = self.resolve_par_alias_targets(target, locals, local_aliases);
                        let mut snap = inner_bounds.clone();
                        snap.locals_snap = locals.clone();
                        for (buf, base_idx) in targets {
                            let raw_indices = if base_idx.is_empty() {
                                indices.clone()
                            } else {
                                base_idx
                            };
                            let eff_indices: Vec<Expr> = raw_indices
                                .iter()
                                .map(|e| expand_par_index_expr(e, &inner_bounds.defs, 0))
                                .collect();
                            writes.entry(buf.clone()).or_default().push((
                                eff_indices.clone(),
                                *span,
                                *id,
                                snap.clone(),
                                locals.clone(),
                                *par_var_shadowed,
                            ));
                            if *op != AssignOp::Assign {
                                reads.entry(buf).or_default().push((
                                    eff_indices,
                                    *span,
                                    *id,
                                    *par_var_shadowed,
                                    snap.clone(),
                                ));
                            }
                        }
                        for idx in indices {
                            self.collect_par_accesses_expr(
                                par_var,
                                *par_var_shadowed,
                                idx,
                                locals,
                                inner_bounds,
                                local_aliases,
                                writes,
                                reads,
                            );
                        }
                    }
                    ExprKind::Path(p) if p.segments.len() == 1 => {
                        let v = &p.segments[0];
                        inner_bounds.defs.remove(v);
                        if !locals.contains(v) {
                            let mut snap = inner_bounds.clone();
                            snap.locals_snap = locals.clone();
                            for (buf, idx) in self.resolve_par_alias_targets(lhs, locals, local_aliases) {
                                writes.entry(buf).or_default().push((
                                    idx,
                                    *span,
                                    *id,
                                    snap.clone(),
                                    locals.clone(),
                                    *par_var_shadowed,
                                ));
                            }
                        } else {
                            let rhs_aliases = self.resolve_par_alias_targets(rhs, locals, local_aliases);
                            if !rhs_aliases.is_empty() {
                                local_aliases.entry(v.clone()).or_default().extend(rhs_aliases);
                            }
                        }
                    }
                    ExprKind::FieldAccess { target, .. } => {
                        for (buf, idx) in self.resolve_par_alias_targets(target, locals, local_aliases) {
                            writes.entry(buf).or_default().push((
                                idx,
                                *span,
                                *id,
                                inner_bounds.clone(),
                                locals.clone(),
                                *par_var_shadowed,
                            ));
                        }
                    }
                    ExprKind::Unary {
                        op: UnaryOp::Deref,
                        expr: inner,
                    } => {
                        for (buf, idx) in self.resolve_par_alias_targets(inner, locals, local_aliases) {
                            writes.entry(buf.clone()).or_default().push((
                                idx.clone(),
                                *span,
                                *id,
                                inner_bounds.clone(),
                                locals.clone(),
                                *par_var_shadowed,
                            ));
                            if *op != AssignOp::Assign {
                                reads.entry(buf).or_default().push((
                                    idx,
                                    *span,
                                    *id,
                                    *par_var_shadowed,
                                    inner_bounds.clone(),
                                ));
                            }
                        }
                    }
                    _ => {}
                }
            }
            TailStmt::Return { value: Some(v), .. } | TailStmt::Break { value: Some(v), .. } => {
                self.collect_par_accesses_expr(
                    par_var,
                    *par_var_shadowed,
                    v,
                    locals,
                    inner_bounds,
                    local_aliases,
                    writes,
                    reads,
                );
            }
            TailStmt::Invariant { cond, .. } | TailStmt::Assert { cond, .. } => {
                self.collect_par_accesses_expr(
                    par_var,
                    *par_var_shadowed,
                    cond,
                    locals,
                    inner_bounds,
                    local_aliases,
                    writes,
                    reads,
                );
            }
            TailStmt::Expr(e) => {
                self.collect_par_accesses_expr(
                    par_var,
                    *par_var_shadowed,
                    e,
                    locals,
                    inner_bounds,
                    local_aliases,
                    writes,
                    reads,
                );
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_par_accesses_expr(
        &self,
        par_var: &str,
        par_var_shadowed: bool,
        expr: &Expr,
        locals: &mut HashSet<String>,
        inner_bounds: &mut ParIndexEnv,
        local_aliases: &mut HashMap<String, Vec<(String, Vec<Expr>)>>,
        writes: &mut HashMap<
            String,
            Vec<(
                Vec<Expr>,
                Span,
                NodeId,
                ParIndexEnv,
                HashSet<String>,
                bool,
            )>,
        >,
        reads: &mut HashMap<
            String,
            Vec<(Vec<Expr>, Span, NodeId, bool, ParIndexEnv)>,
        >,
    ) {
        match &expr.kind {
            ExprKind::Index { target, indices } => {
                let mut snap = inner_bounds.clone();
                snap.locals_snap = locals.clone();
                for (buf, base_idx) in self.resolve_par_alias_targets(target, locals, local_aliases) {
                    let raw_idx = if base_idx.is_empty() {
                        indices.clone()
                    } else {
                        base_idx
                    };
                    let eff_idx: Vec<Expr> = raw_idx
                        .iter()
                        .map(|e| expand_par_index_expr(e, &inner_bounds.defs, 0))
                        .collect();
                    reads.entry(buf).or_default().push((
                        eff_idx,
                        expr.span,
                        expr.id,
                        par_var_shadowed,
                        snap.clone(),
                    ));
                }
                for idx in indices {
                    self.collect_par_accesses_expr(
                        par_var,
                        par_var_shadowed,
                        idx,
                        locals,
                        inner_bounds,
                        local_aliases,
                        writes,
                        reads,
                    );
                }
            }
            ExprKind::Unary {
                op: UnaryOp::Deref,
                expr: inner,
            } => {
                for (buf, idx) in self.resolve_par_alias_targets(inner, locals, local_aliases) {
                    if !idx.is_empty() {
                        reads.entry(buf).or_default().push((
                            idx,
                            expr.span,
                            expr.id,
                            par_var_shadowed,
                            inner_bounds.clone(),
                        ));
                    }
                }
                self.collect_par_accesses_expr(
                    par_var,
                    par_var_shadowed,
                    inner,
                    locals,
                    inner_bounds,
                    local_aliases,
                    writes,
                    reads,
                );
            }
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Cast { expr: inner, .. }
            | ExprKind::FieldAccess { target: inner, .. } => {
                self.collect_par_accesses_expr(
                    par_var,
                    par_var_shadowed,
                    inner,
                    locals,
                    inner_bounds,
                    local_aliases,
                    writes,
                    reads,
                );
            }
            ExprKind::Binary { lhs, rhs, .. } | ExprKind::Range { start: lhs, end: rhs, .. } => {
                self.collect_par_accesses_expr(
                    par_var,
                    par_var_shadowed,
                    lhs,
                    locals,
                    inner_bounds,
                    local_aliases,
                    writes,
                    reads,
                );
                self.collect_par_accesses_expr(
                    par_var,
                    par_var_shadowed,
                    rhs,
                    locals,
                    inner_bounds,
                    local_aliases,
                    writes,
                    reads,
                );
            }
            ExprKind::Call { callee, args, .. } => {
                let callee_name = match &callee.kind {
                    ExprKind::Path(p) => Some(p.as_joined()),
                    _ => None,
                };
                let fn_info = callee_name.as_deref().and_then(|n| self.fns.get(n));
                let builtin_mut_args: &'static [usize] = match callee_name.as_deref() {
                    Some(
                        "bitnet_gemv_t2"
                        | "bitnet_gemv_t2_cpu"
                        | "bitnet_gemm_t2_cpu"
                        | "bitnet_gemv_b1"
                        | "bitnet_gemv_b1_cpu"
                        | "mpo_forward"
                        | "tensor_rmsnorm_f32"
                        | "tensor_silu_mul_f32"
                        | "tensor_kl_div_f32"
                        | "gpu_dispatch_rgb",
                    ) => &[2],
                    Some("flash_gqa_decode" | "flash_gqa_decode_cpu" | "mpo_backward_adamw") => &[3],
                    Some("mpo_export_f32" | "tensor_softmax_f32" | "read_bytes" | "cli_arg_bytes") => &[1],
                    Some("tensor_rope_f32") => &[0, 1],
                    Some("tensor_adamw_f32") => &[0, 2, 3],
                    Some("store_le32" | "store_be32") => &[0],
                    _ => &[],
                };
                let mut call_snap = inner_bounds.clone();
                call_snap.locals_snap = locals.clone();
                if let ExprKind::FieldAccess { target, field } = &callee.kind {
                    if field == "as_flat_mut" {
                        for (buf, idx) in self.resolve_par_alias_targets(target, locals, local_aliases) {
                            let eff_idx: Vec<Expr> = idx
                                .iter()
                                .map(|e| expand_par_index_expr(e, &inner_bounds.defs, 0))
                                .collect();
                            writes.entry(buf).or_default().push((
                                eff_idx,
                                expr.span,
                                expr.id,
                                call_snap.clone(),
                                locals.clone(),
                                par_var_shadowed,
                            ));
                        }
                    }
                }
                self.collect_par_accesses_expr(
                    par_var,
                    par_var_shadowed,
                    callee,
                    locals,
                    inner_bounds,
                    local_aliases,
                    writes,
                    reads,
                );
                for (i, a) in args.iter().enumerate() {
                    let is_mut_param = builtin_mut_args.contains(&i)
                        || fn_info.and_then(|fi| fi.params.get(i)).is_some_and(|(_, pt, _)| {
                            matches!(pt, HirType::MutRef { .. } | HirType::Ptr { is_mut: true, .. })
                        });
                    match &a.value.kind {
                        ExprKind::Unary {
                            op: UnaryOp::RefMut,
                            expr: inner,
                        } => {
                            for (buf, idx) in self.resolve_par_alias_targets(inner, locals, local_aliases) {
                                let eff_idx: Vec<Expr> = idx
                                    .iter()
                                    .map(|e| expand_par_index_expr(e, &inner_bounds.defs, 0))
                                    .collect();
                                writes.entry(buf).or_default().push((
                                    eff_idx,
                                    a.span,
                                    expr.id,
                                    call_snap.clone(),
                                    locals.clone(),
                                    par_var_shadowed,
                                ));
                            }
                        }
                        _ if is_mut_param => {
                            for (buf, idx) in self.resolve_par_alias_targets(&a.value, locals, local_aliases) {
                                let eff_idx: Vec<Expr> = idx
                                    .iter()
                                    .map(|e| expand_par_index_expr(e, &inner_bounds.defs, 0))
                                    .collect();
                                writes.entry(buf).or_default().push((
                                    eff_idx,
                                    a.span,
                                    expr.id,
                                    call_snap.clone(),
                                    locals.clone(),
                                    par_var_shadowed,
                                ));
                            }
                        }
                        _ => {
                            for (buf, idx) in self.resolve_par_alias_targets(&a.value, locals, local_aliases) {
                                let eff_idx: Vec<Expr> = idx
                                    .iter()
                                    .map(|e| expand_par_index_expr(e, &inner_bounds.defs, 0))
                                    .collect();
                                reads.entry(buf).or_default().push((
                                    eff_idx,
                                    a.span,
                                    expr.id,
                                    par_var_shadowed,
                                    call_snap.clone(),
                                ));
                            }
                        }
                    }
                    self.collect_par_accesses_expr(
                        par_var,
                        par_var_shadowed,
                        &a.value,
                        locals,
                        inner_bounds,
                        local_aliases,
                        writes,
                        reads,
                    );
                }
            }
            ExprKind::Tuple(es) | ExprKind::Array(es) => {
                for e in es {
                    self.collect_par_accesses_expr(
                        par_var,
                        par_var_shadowed,
                        e,
                        locals,
                        inner_bounds,
                        local_aliases,
                        writes,
                        reads,
                    );
                }
            }
            ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
                self.collect_par_accesses_block(
                    par_var,
                    par_var_shadowed,
                    b,
                    locals,
                    inner_bounds,
                    local_aliases,
                    writes,
                    reads,
                );
            }
            ExprKind::If { .. } => {
                let mut cur = expr;
                while let ExprKind::If {
                    cond,
                    then_block,
                    else_branch,
                } = &cur.kind
                {
                    self.collect_par_accesses_expr(
                        par_var,
                        par_var_shadowed,
                        cond,
                        locals,
                        inner_bounds,
                        local_aliases,
                        writes,
                        reads,
                    );
                    self.collect_par_accesses_block(
                        par_var,
                        par_var_shadowed,
                        then_block,
                        locals,
                        inner_bounds,
                        local_aliases,
                        writes,
                        reads,
                    );
                    match else_branch {
                        Some(ElseBranch::Block(b)) => {
                            self.collect_par_accesses_block(
                                par_var,
                                par_var_shadowed,
                                b,
                                locals,
                                inner_bounds,
                                local_aliases,
                                writes,
                                reads,
                            );
                            break;
                        }
                        Some(ElseBranch::If(e)) => {
                            cur = e;
                        }
                        None => break,
                    }
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.collect_par_accesses_expr(
                    par_var,
                    par_var_shadowed,
                    scrutinee,
                    locals,
                    inner_bounds,
                    local_aliases,
                    writes,
                    reads,
                );
                for arm in arms {
                    let mut al = locals.clone();
                    let mut arm_bounds = inner_bounds.clone();
                    self.bind_pattern_names(&arm.pattern, &mut al);
                    let mut arm_aliases = local_aliases.clone();
                    let mut arm_bound = HashSet::new();
                    self.bind_pattern_names(&arm.pattern, &mut arm_bound);
                    let mut arm_par_shadowed = par_var_shadowed;
                    for nm in arm_bound {
                        if nm == par_var {
                            arm_par_shadowed = true;
                        }
                        arm_bounds.bounds.remove(&nm);
                        arm_bounds.defs.remove(&nm);
                        arm_aliases.remove(&nm);
                    }
                    self.collect_par_accesses_expr(
                        par_var,
                        arm_par_shadowed,
                        &arm.body,
                        &mut al,
                        &mut arm_bounds,
                        &mut arm_aliases,
                        writes,
                        reads,
                    );
                }
            }
            ExprKind::Closure { params, body, .. } => {
                let mut cl_locals = locals.clone();
                let mut cl_bounds = inner_bounds.clone();
                let mut cl_aliases = local_aliases.clone();
                let mut cl_par_shadowed = par_var_shadowed;
                for p in params {
                    if p.name == par_var {
                        cl_par_shadowed = true;
                    }
                    cl_locals.insert(p.name.clone());
                    cl_bounds.bounds.remove(&p.name);
                    cl_bounds.defs.remove(&p.name);
                    cl_aliases.remove(&p.name);
                }
                self.collect_par_accesses_expr(
                    par_var,
                    cl_par_shadowed,
                    body,
                    &mut cl_locals,
                    &mut cl_bounds,
                    &mut cl_aliases,
                    writes,
                    reads,
                );
            }
            _ => {}
        }
    }


    fn check_par_impure_calls(&mut self, body: &Block) {
        let mut bad = Vec::new();
        self.collect_par_impure_block(body, &mut bad);
        for (cname, span, nid) in bad {
            self.diag(
                "E_PAR_IMPURE",
                format!(
                    "parallel loop/block cannot call impure extern FFI or I/O function `{}`",
                    cname
                ),
                span,
                Some(nid),
            );
        }
    }

    fn collect_par_impure_block(&self, blk: &Block, out: &mut Vec<(String, Span, NodeId)>) {
        for s in &blk.stmts {
            match s {
                Stmt::Tail(ts) => self.collect_par_impure_tail(ts, out),
                Stmt::ParBlock { body, .. } | Stmt::Unsafe { body, .. } => {
                    self.collect_par_impure_block(body, out);
                }
                Stmt::ParFor { iter, body, .. } | Stmt::For { iter, body, .. } => {
                    self.collect_par_impure_expr(iter, out);
                    self.collect_par_impure_block(body, out);
                }
                Stmt::While { cond, body, .. } => {
                    self.collect_par_impure_expr(cond, out);
                    self.collect_par_impure_block(body, out);
                }
            }
        }
        if let Some(tail) = &blk.tail {
            self.collect_par_impure_tail(tail, out);
        }
    }

    fn collect_par_impure_tail(&self, ts: &TailStmt, out: &mut Vec<(String, Span, NodeId)>) {
        match ts {
            TailStmt::Let { init, .. } => self.collect_par_impure_expr(init, out),
            TailStmt::Assign { lhs, rhs, .. } => {
                self.collect_par_impure_expr(lhs, out);
                self.collect_par_impure_expr(rhs, out);
            }
            TailStmt::Return { value: Some(v), .. } | TailStmt::Break { value: Some(v), .. } => {
                self.collect_par_impure_expr(v, out);
            }
            TailStmt::Invariant { cond, .. } | TailStmt::Assert { cond, .. } => {
                self.collect_par_impure_expr(cond, out);
            }
            TailStmt::Expr(e) => self.collect_par_impure_expr(e, out),
            _ => {}
        }
    }

    fn collect_par_impure_expr(&self, expr: &Expr, out: &mut Vec<(String, Span, NodeId)>) {
        match &expr.kind {
            ExprKind::Call { callee, args, .. } => {
                if let ExprKind::Path(p) = &callee.kind {
                    let cname = p.as_joined();
                    let direct_io = matches!(
                        cname.as_str(),
                        "print_f64"
                            | "print_i64"
                            | "print_str"
                            | "print_bool"
                            | "eprint_f64"
                            | "eprint_i64"
                            | "eprint_str"
                            | "now_ns"
                            | "write_ppm"
                            | "write_bytes"
                            | "read_bytes"
                            | "write_stdout_bytes"
                            | "cli_arg_count"
                            | "cli_arg_bytes"
                            | "gpu_shader_load"
                            | "gpu_dispatch_rgb"
                            | "gpu_shader_free"
                            | "gpu_gfx_live_allocs"
                    ) && !self.fns.get(&cname).is_some_and(|fi| fi.is_pure);
                    if direct_io || self.fn_has_impure_ffi.contains(&cname) {
                        out.push((cname, expr.span, expr.id));
                    }
                }
                self.collect_par_impure_expr(callee, out);
                for a in args {
                    self.collect_par_impure_expr(&a.value, out);
                }
            }
            ExprKind::Tuple(es) | ExprKind::Array(es) => {
                for e in es {
                    self.collect_par_impure_expr(e, out);
                }
            }
            ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
                self.collect_par_impure_block(b, out);
            }
            ExprKind::Unary { expr: e, .. }
            | ExprKind::Cast { expr: e, .. }
            | ExprKind::FieldAccess { target: e, .. } => self.collect_par_impure_expr(e, out),
            ExprKind::Binary { lhs, rhs, .. } | ExprKind::Range { start: lhs, end: rhs, .. } => {
                self.collect_par_impure_expr(lhs, out);
                self.collect_par_impure_expr(rhs, out);
            }
            ExprKind::Index { target, indices } => {
                self.collect_par_impure_expr(target, out);
                for idx in indices {
                    self.collect_par_impure_expr(idx, out);
                }
            }
            ExprKind::If { .. } => {
                let mut cur = expr;
                while let ExprKind::If {
                    cond,
                    then_block,
                    else_branch,
                } = &cur.kind
                {
                    self.collect_par_impure_expr(cond, out);
                    self.collect_par_impure_block(then_block, out);
                    match else_branch {
                        Some(ElseBranch::Block(b)) => {
                            self.collect_par_impure_block(b, out);
                            break;
                        }
                        Some(ElseBranch::If(e)) => {
                            cur = e;
                        }
                        None => break,
                    }
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.collect_par_impure_expr(scrutinee, out);
                for arm in arms {
                    self.collect_par_impure_expr(&arm.body, out);
                }
            }
            ExprKind::ParReduce {
                init, iter, body, ..
            } => {
                self.collect_par_impure_expr(init, out);
                self.collect_par_impure_expr(iter, out);
                self.collect_par_impure_block(body, out);
            }
            _ => {}
        }
    }

    fn extract_par_partition(
        &self,
        idx_expr: &Expr,
        par_var: &str,
        par_var_shadowed: bool,
        inner_bounds: &HashMap<String, Option<Expr>>,
        par_locals: &HashSet<String>,
    ) -> Option<ParPartition> {
        if par_var_shadowed {
            return None;
        }
        fn strip_casts(mut e: &Expr) -> &Expr {
            while let ExprKind::Cast { expr, .. } = &e.kind {
                e = expr;
            }
            e
        }
        fn contains_var(e: &Expr, var: &str) -> bool {
            match &e.kind {
                ExprKind::Path(p) => p.segments.len() == 1 && p.segments[0] == var,
                ExprKind::Binary { lhs, rhs, .. } => {
                    contains_var(lhs, var) || contains_var(rhs, var)
                }
                ExprKind::Unary { expr, .. } | ExprKind::Cast { expr, .. } => {
                    contains_var(expr, var)
                }
                _ => false,
            }
        }
        fn eval_const_int(
            e: &Expr,
            const_ints: &HashMap<String, i128>,
            par_var: &str,
            par_locals: &HashSet<String>,
        ) -> Option<i128> {
            match &e.kind {
                ExprKind::Literal(Literal::Int { value, .. }) => i128::try_from(*value).ok(),
                ExprKind::Path(p) if p.segments.len() == 1 => {
                    let n = &p.segments[0];
                    if n != par_var && !par_locals.contains(n) {
                        const_ints.get(n).copied()
                    } else {
                        None
                    }
                }
                ExprKind::Unary {
                    op: UnaryOp::Neg,
                    expr,
                } => eval_const_int(expr, const_ints, par_var, par_locals)?.checked_neg(),
                ExprKind::Binary {
                    op: BinOp::Add,
                    lhs,
                    rhs,
                } => eval_const_int(lhs, const_ints, par_var, par_locals)?
                    .checked_add(eval_const_int(rhs, const_ints, par_var, par_locals)?),
                ExprKind::Binary {
                    op: BinOp::Sub,
                    lhs,
                    rhs,
                } => eval_const_int(lhs, const_ints, par_var, par_locals)?
                    .checked_sub(eval_const_int(rhs, const_ints, par_var, par_locals)?),
                ExprKind::Binary {
                    op: BinOp::Mul,
                    lhs,
                    rhs,
                } => eval_const_int(lhs, const_ints, par_var, par_locals)?
                    .checked_mul(eval_const_int(rhs, const_ints, par_var, par_locals)?),
                ExprKind::Cast { expr, .. } => eval_const_int(expr, const_ints, par_var, par_locals),
                _ => None,
            }
        }
        fn is_pure_outer_invariant(
            e: &Expr,
            par_var: &str,
            par_locals: &HashSet<String>,
        ) -> bool {
            match &e.kind {
                ExprKind::Literal(_) => true,
                ExprKind::Path(p) if p.segments.len() == 1 => {
                    let n = &p.segments[0];
                    n != par_var && !par_locals.contains(n)
                }
                ExprKind::Binary { lhs, rhs, .. } => {
                    is_pure_outer_invariant(lhs, par_var, par_locals)
                        && is_pure_outer_invariant(rhs, par_var, par_locals)
                }
                ExprKind::Unary { expr, .. } | ExprKind::Cast { expr, .. } => {
                    is_pure_outer_invariant(expr, par_var, par_locals)
                }
                _ => false,
            }
        }
        fn split_mul_par<'a>(e: &'a Expr, par_var: &str) -> Option<(&'a Expr, &'a Expr)> {
            let e = strip_casts(e);
            if let ExprKind::Binary {
                op: BinOp::Mul,
                lhs,
                rhs,
            } = &e.kind
            {
                let lc = contains_var(lhs, par_var);
                let rc = contains_var(rhs, par_var);
                if lc && !rc {
                    Some((lhs.as_ref(), rhs.as_ref()))
                } else if rc && !lc {
                    Some((rhs.as_ref(), lhs.as_ref()))
                } else {
                    None
                }
            } else {
                None
            }
        }
        /// Matches `offset` bounded strictly in `[0, stride)`:
        /// 1. `offset` is an inner loop var `for v in 0..stride` (with outer-invariant `stride`, not const <= 0), OR
        /// 2. `stride` and `offset` are compile-time constants with `stride > 0` and `0 <= offset < stride`, OR
        /// 3. Distributed nested stride: `stride` is `w * c_stride` (const `c_stride > 0`) and `offset` is
        ///    `px * c_stride` or `px * c_stride + c` where `px in 0..w` and `0 <= c < c_stride`.
        fn prove_offset_lt_stride(
            offset: &Expr,
            stride: &Expr,
            par_var: &str,
            inner_bounds: &HashMap<String, Option<Expr>>,
            par_locals: &HashSet<String>,
            const_ints: &HashMap<String, i128>,
        ) -> Option<Vec<Expr>> {
            let offset = strip_casts(offset);
            let stride = strip_casts(stride);
            if let ExprKind::Path(p) = &offset.kind {
                if p.segments.len() == 1 {
                    if let Some(Some(bound)) = inner_bounds.get(&p.segments[0]) {
                        let b = strip_casts(bound);
                        if expr_structurally_eq(stride, b)
                            && is_pure_outer_invariant(b, par_var, par_locals)
                            && eval_const_int(b, const_ints, par_var, par_locals).map_or(true, |v| v > 0)
                        {
                            return Some(vec![b.clone()]);
                        }
                        if let (Some(sv), Some(bv)) = (
                            eval_const_int(stride, const_ints, par_var, par_locals),
                            eval_const_int(b, const_ints, par_var, par_locals),
                        ) {
                            if sv > 0 && bv > 0 && bv <= sv {
                                return Some(vec![stride.clone()]);
                            }
                        }
                    }
                }
            }
            if let (Some(s), Some(cv)) = (
                eval_const_int(stride, const_ints, par_var, par_locals),
                eval_const_int(offset, const_ints, par_var, par_locals),
            ) {
                if s > 0 && (0..s).contains(&cv) {
                    return Some(vec![stride.clone()]);
                }
            }
            // Distributed case: `stride = w * C` (const C > 0), `offset = px * C (+ c)` with `px in 0..w`, `0 <= c < C`
            if let ExprKind::Binary {
                op: BinOp::Mul,
                lhs: sl,
                rhs: sr,
            } = &stride.kind
            {
                let (w_expr, c_stride_expr, cs) =
                    if let Some(cv) = eval_const_int(sr, const_ints, par_var, par_locals).filter(|&v| v > 0) {
                        (strip_casts(sl), strip_casts(sr), cv)
                    } else if let Some(cv) = eval_const_int(sl, const_ints, par_var, par_locals).filter(|&v| v > 0) {
                        (strip_casts(sr), strip_casts(sl), cv)
                    } else {
                        return None;
                    };
                let (px_mul_side, c_val) = match &offset.kind {
                    ExprKind::Binary {
                        op: BinOp::Add,
                        lhs: ol,
                        rhs: or_,
                    } => {
                        if let Some(cv) = eval_const_int(or_, const_ints, par_var, par_locals) {
                            (strip_casts(ol), cv)
                        } else if let Some(cv) = eval_const_int(ol, const_ints, par_var, par_locals) {
                            (strip_casts(or_), cv)
                        } else {
                            return None;
                        }
                    }
                    _ => (offset, 0),
                };
                if !(0..cs).contains(&c_val) {
                    return None;
                }
                if let ExprKind::Binary {
                    op: BinOp::Mul,
                    lhs: ml,
                    rhs: mr,
                } = &px_mul_side.kind
                {
                    let px_expr = if eval_const_int(mr, const_ints, par_var, par_locals) == Some(cs) {
                        strip_casts(ml)
                    } else if eval_const_int(ml, const_ints, par_var, par_locals) == Some(cs) {
                        strip_casts(mr)
                    } else {
                        return None;
                    };
                    if let ExprKind::Path(p) = &px_expr.kind {
                        if p.segments.len() == 1 {
                            if let Some(Some(bound)) = inner_bounds.get(&p.segments[0]) {
                                let b = strip_casts(bound);
                                if expr_structurally_eq(w_expr, b)
                                    && is_pure_outer_invariant(b, par_var, par_locals)
                                    && eval_const_int(b, const_ints, par_var, par_locals).map_or(true, |v| v > 0)
                                {
                                    return Some(vec![b.clone(), c_stride_expr.clone()]);
                                }
                            }
                        }
                    }
                }
            }
            None
        }

        fn parse_part(
            e: &Expr,
            par_var: &str,
            inner_bounds: &HashMap<String, Option<Expr>>,
            par_locals: &HashSet<String>,
            const_ints: &HashMap<String, i128>,
        ) -> Option<ParPartition> {
            let e = strip_casts(e);
            match &e.kind {
                ExprKind::Path(p) if p.segments.len() == 1 && p.segments[0] == par_var => {
                    Some(ParPartition {
                        par_shift: None,
                        strides: Vec::new(),
                        outer_off: None,
                    })
                }
                ExprKind::Binary {
                    op: BinOp::Add,
                    lhs,
                    rhs,
                } => {
                    let lc = contains_var(lhs, par_var);
                    let rc = contains_var(rhs, par_var);
                    let (par_side, other_side) = if lc && !rc {
                        (lhs.as_ref(), rhs.as_ref())
                    } else if rc && !lc {
                        (rhs.as_ref(), lhs.as_ref())
                    } else {
                        return None;
                    };
                    if let Some((sub, stride)) = split_mul_par(par_side, par_var) {
                        let mut p = parse_part(sub, par_var, inner_bounds, par_locals, const_ints)?;
                        if p.outer_off.is_some() {
                            return None;
                        }
                        let factors = prove_offset_lt_stride(
                            other_side,
                            stride,
                            par_var,
                            inner_bounds,
                            par_locals,
                            const_ints,
                        )?;
                        p.strides.extend(factors);
                        return Some(p);
                    }
                    // Also allow `(py * (w * C) + px * C) + c` where `par_side` already has `(w, C)` via `px * C`
                    let mut p = parse_part(par_side, par_var, inner_bounds, par_locals, const_ints)?;
                    if !is_pure_outer_invariant(other_side, par_var, par_locals) {
                        return None;
                    }
                    if p.strides.is_empty() && p.par_shift.is_none() && p.outer_off.is_none() {
                        p.par_shift = Some((true, strip_casts(other_side).clone()));
                        Some(p)
                    } else if p.outer_off.is_none() {
                        p.outer_off = Some((true, strip_casts(other_side).clone()));
                        Some(p)
                    } else {
                        None
                    }
                }
                ExprKind::Binary {
                    op: BinOp::Sub,
                    lhs,
                    rhs,
                } => {
                    if !contains_var(lhs, par_var)
                        || contains_var(rhs, par_var)
                        || !is_pure_outer_invariant(rhs, par_var, par_locals)
                    {
                        return None;
                    }
                    let mut p = parse_part(lhs, par_var, inner_bounds, par_locals, const_ints)?;
                    if p.strides.is_empty() && p.par_shift.is_none() && p.outer_off.is_none() {
                        p.par_shift = Some((false, strip_casts(rhs).clone()));
                        Some(p)
                    } else if p.outer_off.is_none() {
                        p.outer_off = Some((false, strip_casts(rhs).clone()));
                        Some(p)
                    } else {
                        None
                    }
                }
                ExprKind::Binary {
                    op: BinOp::Mul,
                    lhs,
                    rhs,
                } => {
                    let lc = contains_var(lhs, par_var);
                    let rc = contains_var(rhs, par_var);
                    let (sub, factor) = if lc && !rc {
                        (lhs.as_ref(), rhs.as_ref())
                    } else if rc && !lc {
                        (rhs.as_ref(), lhs.as_ref())
                    } else {
                        return None;
                    };
                    let fval = eval_const_int(factor, const_ints, par_var, par_locals)?;
                    if fval <= 0 {
                        return None;
                    }
                    let mut p = parse_part(sub, par_var, inner_bounds, par_locals, const_ints)?;
                    if p.outer_off.is_some() {
                        return None;
                    }
                    p.strides.push(strip_casts(factor).clone());
                    Some(p)
                }
                ExprKind::Range {
                    start,
                    end,
                    inclusive: false,
                } => {
                    // Disjoint per-iteration subslice partition:
                    //   `k * S .. (k + 1) * S` OR `k * S .. k * S + S` (with constant S > 0 or outer invariant S).
                    let st = strip_casts(start);
                    let en = strip_casts(end);
                    let (sub, stride_expr) = split_mul_par(st, par_var)?;
                    if !is_pure_outer_invariant(stride_expr, par_var, par_locals) {
                        return None;
                    }
                    if let Some(sv) = eval_const_int(stride_expr, const_ints, par_var, par_locals) {
                        if sv <= 0 {
                            return None;
                        }
                    }
                    let mut p = parse_part(sub, par_var, inner_bounds, par_locals, const_ints)?;
                    if p.outer_off.is_some() {
                        return None;
                    }
                    // Verify `end` is strictly `start + stride` or `(sub + 1) * stride` (width <= stride).
                    let end_ok = match &en.kind {
                        ExprKind::Binary {
                            op: BinOp::Add,
                            lhs,
                            rhs,
                        } => {
                            let l = strip_casts(lhs);
                            let r = strip_casts(rhs);
                            (expr_structurally_eq(l, st) && expr_structurally_eq(r, stride_expr))
                                || (expr_structurally_eq(r, st)
                                    && expr_structurally_eq(l, stride_expr))
                        }
                        ExprKind::Binary {
                            op: BinOp::Mul,
                            lhs,
                            rhs,
                        } => {
                            let (esub, estr) = if expr_structurally_eq(strip_casts(rhs), stride_expr)
                            {
                                (strip_casts(lhs), strip_casts(rhs))
                            } else if expr_structurally_eq(strip_casts(lhs), stride_expr) {
                                (strip_casts(rhs), strip_casts(lhs))
                            } else {
                                return None;
                            };
                            let _ = estr;
                            matches!(
                                &esub.kind,
                                ExprKind::Binary { op: BinOp::Add, lhs: al, rhs: ar }
                                    if (expr_structurally_eq(strip_casts(al), strip_casts(sub))
                                            && eval_const_int(ar, const_ints, par_var, par_locals) == Some(1))
                                        || (expr_structurally_eq(strip_casts(ar), strip_casts(sub))
                                            && eval_const_int(al, const_ints, par_var, par_locals) == Some(1))
                            )
                        }
                        _ => false,
                    };
                    if !end_ok {
                        return None;
                    }
                    p.strides.push(strip_casts(stride_expr).clone());
                    Some(p)
                }
                _ => None,
            }
        }
        parse_part(idx_expr, par_var, inner_bounds, par_locals, &self.const_int_vals)
    }

    fn root_var_name(&self, expr: &Expr) -> Option<String> {
        match &expr.kind {
            ExprKind::Path(p) if p.segments.len() == 1 => Some(p.segments[0].clone()),
            ExprKind::FieldAccess { target, .. } | ExprKind::Index { target, .. } => {
                self.root_var_name(target)
            }
            ExprKind::Unary {
                op: UnaryOp::Deref | UnaryOp::Ref | UnaryOp::RefMut,
                expr: inner,
            } => self.root_var_name(inner),
            _ => None,
        }
    }

    fn resolve_cast_type(&mut self, ct: &CastType) -> HirType {
        match ct {
            CastType::Path(p) => {
                let dummy = TypeExpr {
                    id: NodeId(0),
                    span: p.span,
                    mode: None,
                    base: BaseType::Named {
                        path: p.clone(),
                        type_args: Vec::new(),
                    },
                    region: None,
                };
                self.resolve_type_expr(&dummy, &HashMap::new(), &HashMap::new())
            }
            CastType::Ptr { is_mut, inner } => HirType::Ptr {
                is_mut: *is_mut,
                inner: Box::new(self.resolve_cast_type(inner)),
            },
            CastType::Paren(t) => self.resolve_type_expr(t, &HashMap::new(), &HashMap::new()),
        }
    }

    fn check_binary_op_types(
        &mut self,
        op: BinOp,
        lty: &HirType,
        rty: &HirType,
        span: Span,
        node_id: NodeId,
    ) -> HirType {
        let is_unresolved = |t: &HirType| {
            matches!(
                t,
                HirType::Infer(_) | HirType::Never | HirType::TypeParam { .. } | HirType::Named(_)
            )
        };
        let is_int = |t: &HirType| matches!(t, HirType::Int(_) | HirType::UInt(_));
        let is_float = |t: &HirType| matches!(t, HirType::Float(_));

        match op {
            BinOp::OrOr | BinOp::AndAnd => {
                self.unify_infer(lty, &HirType::Bool);
                self.unify_infer(rty, &HirType::Bool);
                let rl = self.resolve_infer(lty);
                let rr = self.resolve_infer(rty);
                if (!is_unresolved(&rl) && !matches!(rl, HirType::Bool))
                    || (!is_unresolved(&rr) && !matches!(rr, HirType::Bool))
                {
                    self.diag(
                        "E_TYPE_MISMATCH",
                        format!(
                            "logical operator `{}` requires `bool` operands, got `{:?}` and `{:?}`",
                            op.as_str(),
                            rl,
                            rr
                        ),
                        span,
                        Some(node_id),
                    );
                }
                HirType::Bool
            }
            BinOp::Eq | BinOp::Neq => {
                self.unify_infer(lty, rty);
                let rl = self.resolve_infer(lty);
                let rr = self.resolve_infer(rty);
                if !is_unresolved(&rl)
                    && !is_unresolved(&rr)
                    && !self.types_structurally_compatible(&rl, &rr)
                {
                    self.diag(
                        "E_TYPE_MISMATCH",
                        format!(
                            "cannot compare values of incompatible types `{:?}` and `{:?}`",
                            rl, rr
                        ),
                        span,
                        Some(node_id),
                    );
                }
                HirType::Bool
            }
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                self.unify_infer(lty, rty);
                let rl = self.resolve_infer(lty);
                let rr = self.resolve_infer(rty);
                let orderable_pair = (is_int(&rl) && is_int(&rr))
                    || match (&rl, &rr) {
                        (HirType::Float(a), HirType::Float(b)) => a == b,
                        (HirType::Char, HirType::Char) | (HirType::Str, HirType::Str) => true,
                        _ => false,
                    };
                if !is_unresolved(&rl) && !is_unresolved(&rr) && !orderable_pair {
                    self.diag(
                        "E_TYPE_MISMATCH",
                        format!(
                            "comparison operator `{}` is not valid for types `{:?}` and `{:?}`",
                            op.as_str(),
                            rl,
                            rr
                        ),
                        span,
                        Some(node_id),
                    );
                }
                HirType::Bool
            }
            BinOp::BitOr | BinOp::BitXor | BinOp::BitAnd | BinOp::Shl | BinOp::Shr => {
                self.unify_infer(lty, rty);
                let rl = self.resolve_infer(lty);
                let rr = self.resolve_infer(rty);
                if (!is_unresolved(&rl) && !is_int(&rl)) || (!is_unresolved(&rr) && !is_int(&rr)) {
                    self.diag(
                        "E_TYPE_MISMATCH",
                        format!(
                            "bitwise/shift operator `{}` requires integer operands, got `{:?}` and `{:?}`",
                            op.as_str(),
                            rl,
                            rr
                        ),
                        span,
                        Some(node_id),
                    );
                }
                if is_unresolved(&rl) { rr } else { rl }
            }
            BinOp::MatMul => {
                let reg = if self.current_region() > 0 {
                    Some(self.current_region())
                } else {
                    None
                };
                let rl = self.resolve_infer(lty);
                let rr = self.resolve_infer(rty);
                let elem_rank_of = |t: &HirType| -> Option<(HirType, usize)> {
                    match t {
                        HirType::Tensor { elem, rank, .. } => Some(((**elem).clone(), *rank)),
                        HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => {
                            match inner.as_ref() {
                                HirType::Tensor { elem, rank, .. } => Some(((**elem).clone(), *rank)),
                                _ => None,
                            }
                        }
                        _ => None,
                    }
                };
                match (elem_rank_of(&rl), elem_rank_of(&rr)) {
                    (Some((el, _)), Some((er, r_rank))) => {
                        let quantized_f32_matmul = matches!(
                            (&el, &er),
                            (HirType::Trit2 | HirType::Bit1, HirType::Float(32))
                        );
                        if !quantized_f32_matmul && !self.types_structurally_compatible(&el, &er) {
                            self.diag(
                                "E_TYPE_MISMATCH",
                                format!(
                                    "matrix multiplication `@` element types `{:?}` and `{:?}` do not match",
                                    el, er
                                ),
                                span,
                                Some(node_id),
                            );
                        }
                        let out_elem = if quantized_f32_matmul {
                            HirType::Float(32)
                        } else {
                            el
                        };
                        let out_rank = if quantized_f32_matmul && r_rank == 1 {
                            1
                        } else {
                            2
                        };
                        HirType::Tensor {
                            elem: Box::new(out_elem),
                            rank: out_rank,
                            region: reg,
                        }
                    }
                    _ => {
                        if !is_unresolved(&rl) && !is_unresolved(&rr) {
                            self.diag(
                                "E_TYPE_MISMATCH",
                                format!(
                                    "matrix multiplication `@` requires tensor operands, got `{:?}` and `{:?}`",
                                    rl, rr
                                ),
                                span,
                                Some(node_id),
                            );
                        }
                        rl
                    }
                }
            }
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem => {
                self.unify_infer(lty, rty);
                let rl = self.resolve_infer(lty);
                let rr = self.resolve_infer(rty);
                let unwrap_tensor = |t: &HirType| -> Option<(HirType, usize)> {
                    match t {
                        HirType::Tensor { elem, rank, .. } => Some(((**elem).clone(), *rank)),
                        HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => {
                            if let HirType::Tensor { elem, rank, .. } = inner.as_ref() {
                                Some(((**elem).clone(), *rank))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                };
                if !is_unresolved(&rl) && !is_unresolved(&rr) {
                    let valid = if is_int(&rl) && is_int(&rr) {
                        true
                    } else if op != BinOp::Rem && is_float(&rl) && is_float(&rr) {
                        matches!((&rl, &rr), (HirType::Float(a), HirType::Float(b)) if a == b)
                    } else if op != BinOp::Rem {
                        match (unwrap_tensor(&rl), unwrap_tensor(&rr)) {
                            (Some((el, _)), Some((er, _))) => {
                                self.types_structurally_compatible(&el, &er)
                            }
                            _ => false,
                        }
                    } else {
                        false
                    };
                    if !valid {
                        self.diag(
                            "E_TYPE_MISMATCH",
                            format!(
                                "operator `{}` cannot be applied to `{:?}` and `{:?}`",
                                op.as_str(),
                                rl,
                                rr
                            ),
                            span,
                            Some(node_id),
                        );
                    }
                }
                if op != BinOp::Rem {
                    if let (Some((el, rkl)), Some((_, rkr))) =
                        (unwrap_tensor(&rl), unwrap_tensor(&rr))
                    {
                        let reg = if self.current_region() > 0 {
                            Some(self.current_region())
                        } else {
                            None
                        };
                        return HirType::Tensor {
                            elem: Box::new(el),
                            rank: rkl.max(rkr),
                            region: reg,
                        };
                    }
                }
                if is_unresolved(&rl) { rr } else { rl }
            }
        }
    }

    fn types_structurally_compatible(&self, expected: &HirType, actual: &HirType) -> bool {
        let expected = self.resolve_infer(expected);
        let actual = self.resolve_infer(actual);
        if matches!(
            expected,
            HirType::Infer(_) | HirType::Never | HirType::TypeParam { .. }
        ) || matches!(
            actual,
            HirType::Infer(_) | HirType::Never | HirType::TypeParam { .. }
        ) {
            return true;
        }
        match (&expected, &actual) {
            (HirType::Named(a), HirType::Named(b)) => a == b,
            (HirType::Named(_), _) | (_, HirType::Named(_)) => true,
            (HirType::Unit, HirType::Unit)
            | (HirType::Bool, HirType::Bool)
            | (HirType::Bit1, HirType::Bit1)
            | (HirType::Trit2, HirType::Trit2)
            | (HirType::Char, HirType::Char)
            | (HirType::Str, HirType::Str)
            | (HirType::QBit, HirType::QBit) => true,
            (HirType::Bit1 | HirType::Trit2, HirType::Int(_) | HirType::UInt(_))
            | (HirType::Int(_) | HirType::UInt(_), HirType::Bit1 | HirType::Trit2) => true,
            (HirType::Int(_) | HirType::UInt(_), HirType::Int(_) | HirType::UInt(_)) => true,
            (HirType::Float(a), HirType::Float(b)) => a == b,
            (HirType::QReg { dim: d1, .. }, HirType::QReg { dim: d2, .. }) => {
                d1.is_none() || d2.is_none() || d1 == d2
            }
            (
                HirType::Ref { inner: ei, .. },
                HirType::Ref { inner: ai, .. },
            ) => match (ei.as_ref(), ai.as_ref()) {
                (HirType::Slice { elem: e1 }, HirType::Array { elem: e2, .. }) => {
                    self.types_structurally_compatible(e1, e2)
                }
                _ => self.types_structurally_compatible(ei, ai),
            },
            (
                HirType::Ref { inner: ei, .. },
                HirType::MutRef { inner: ai, .. },
            ) if !ei.is_quantum() && !ai.is_quantum() => match (ei.as_ref(), ai.as_ref()) {
                (HirType::Slice { elem: e1 }, HirType::Array { elem: e2, .. }) => {
                    self.types_structurally_compatible(e1, e2)
                }
                _ => self.types_structurally_compatible(ei, ai),
            },
            (
                HirType::MutRef { inner: ei, .. },
                HirType::MutRef { inner: ai, .. },
            ) => match (ei.as_ref(), ai.as_ref()) {
                (HirType::Slice { elem: e1 }, HirType::Array { elem: e2, .. }) => {
                    self.types_structurally_compatible(e1, e2)
                }
                _ => self.types_structurally_compatible(ei, ai),
            },
            (
                HirType::Ptr {
                    is_mut: em,
                    inner: ei,
                },
                HirType::Ptr {
                    is_mut: am,
                    inner: ai,
                },
            ) => (!em || *am) && self.types_structurally_compatible(ei, ai),
            (
                HirType::Array {
                    elem: ee,
                    len: el,
                },
                HirType::Array {
                    elem: ae,
                    len: al,
                },
            ) => {
                (el.is_none() || al.is_none() || el == al)
                    && self.types_structurally_compatible(ee, ae)
            }
            (HirType::Slice { elem: ee }, HirType::Slice { elem: ae })
            | (HirType::Slice { elem: ee }, HirType::RefSlice { elem: ae, .. })
            | (HirType::RefSlice { elem: ee, .. }, HirType::Slice { elem: ae }) => {
                self.types_structurally_compatible(ee, ae)
            }
            (
                HirType::RefSlice {
                    elem: ee,
                    is_mut: em,
                    ..
                },
                HirType::RefSlice {
                    elem: ae,
                    is_mut: am,
                    ..
                },
            ) => (!*em || *am) && self.types_structurally_compatible(ee, ae),
            (HirType::Ref { inner: ei, .. }, HirType::RefSlice { elem: ae, .. }) => {
                match ei.as_ref() {
                    HirType::Slice { elem: ee } => self.types_structurally_compatible(ee, ae),
                    _ => false,
                }
            }
            (
                HirType::MutRef { inner: ei, .. },
                HirType::RefSlice {
                    elem: ae,
                    is_mut: true,
                    ..
                },
            ) => match ei.as_ref() {
                HirType::Slice { elem: ee } => self.types_structurally_compatible(ee, ae),
                _ => false,
            },
            (HirType::RefSlice { elem: ee, is_mut: false, .. }, HirType::Ref { inner: ai, .. }) => {
                match ai.as_ref() {
                    HirType::Slice { elem: ae } | HirType::Array { elem: ae, .. } => {
                        self.types_structurally_compatible(ee, ae)
                    }
                    _ => false,
                }
            }
            (HirType::RefSlice { elem: ee, .. }, HirType::MutRef { inner: ai, .. }) => {
                match ai.as_ref() {
                    HirType::Slice { elem: ae } | HirType::Array { elem: ae, .. } => {
                        self.types_structurally_compatible(ee, ae)
                    }
                    _ => false,
                }
            }
            (HirType::Tensor { elem: ee, .. }, HirType::Tensor { elem: ae, .. }) => {
                self.types_structurally_compatible(ee, ae)
            }
            (HirType::Mps { elem: ee }, HirType::Mps { elem: ae }) => {
                self.types_structurally_compatible(ee, ae)
            }
            (HirType::Tuple(es), HirType::Tuple(as_)) => {
                es.len() == as_.len()
                    && es
                        .iter()
                        .zip(as_.iter())
                        .all(|(e, a)| self.types_structurally_compatible(e, a))
            }
            (HirType::Struct { name: n1, .. }, HirType::Struct { name: n2, .. }) => n1 == n2,
            (HirType::SoaTable { name: n1, .. }, HirType::SoaTable { name: n2, .. }) => n1 == n2,
            (HirType::Enum { name: n1, .. }, HirType::Enum { name: n2, .. }) => n1 == n2,
            (
                HirType::Fn {
                    params: ep,
                    ret: er,
                    ..
                },
                HirType::Fn {
                    params: ap,
                    ret: ar,
                    ..
                },
            ) => {
                ep.len() == ap.len()
                    && ep
                        .iter()
                        .zip(ap.iter())
                        .all(|(e, a)| self.types_structurally_compatible(e, a))
                    && self.types_structurally_compatible(er, ar)
            }
            (
                HirType::Range {
                    elem: ee,
                    inclusive: ei,
                },
                HirType::Range {
                    elem: ae,
                    inclusive: ai,
                },
            ) => ei == ai && self.types_structurally_compatible(ee, ae),
            _ => false,
        }
    }

    fn check_types_compatible(
        &mut self,
        expected: &HirType,
        actual: &HirType,
        span: Span,
        node_id: NodeId,
    ) {
        let expected = self.resolve_infer(expected);
        let actual = self.resolve_infer(actual);
        if matches!(
            expected,
            HirType::Infer(_) | HirType::Never | HirType::TypeParam { .. }
        ) || matches!(
            actual,
            HirType::Infer(_) | HirType::Never | HirType::TypeParam { .. }
        ) {
            return;
        }
        if let (
            HirType::Fn {
                mode: exp_m,
                params: exp_p,
                ret: exp_r,
                ..
            },
            HirType::Fn {
                mode: act_m,
                params: act_p,
                ret: act_r,
                ..
            },
        ) = (&expected, &actual)
        {
            if mode_rank(*act_m) > mode_rank(*exp_m) {
                self.diag(
                    "E_MODE_MISMATCH",
                    format!(
                        "cannot coerce `{:?}` closure/function into `{:?}` function type",
                        act_m, exp_m
                    ),
                    span,
                    Some(node_id),
                );
            }
            if exp_p.len() != act_p.len() {
                self.diag(
                    "E_TYPE_MISMATCH",
                    format!(
                        "function arity mismatch: expected {} param(s), got {}",
                        exp_p.len(),
                        act_p.len()
                    ),
                    span,
                    Some(node_id),
                );
            } else {
                for (ep, ap) in exp_p.iter().zip(act_p.iter()) {
                    self.check_types_compatible(ep, ap, span, node_id);
                }
            }
            self.check_types_compatible(exp_r, act_r, span, node_id);
            return;
        }
        if let (HirType::Unit, other) = (&expected, &actual) {
            if !matches!(other, HirType::Unit) && other.mode() == Mode::Lin {
                self.diag(
                    "E_LIN_LEAK",
                    "linear value returned where unit `()` expected",
                    span,
                    Some(node_id),
                );
                return;
            }
        }
        if !self.types_structurally_compatible(&expected, &actual) {
            self.diag(
                "E_TYPE_MISMATCH",
                format!("type mismatch: expected `{:?}`, got `{:?}`", expected, actual),
                span,
                Some(node_id),
            );
        }
    }

    fn types_compatible(&self, expected: &HirType, actual: &HirType) -> bool {
        self.types_structurally_compatible(expected, actual)
    }

    fn snapshot_binding_states(&self) -> HashMap<(String, NodeId), BindingSnap> {
        let mut snap = HashMap::new();
        for (name, stack) in &self.vars {
            if let Some(b) = stack.last() {
                snap.insert(
                    (name.clone(), b.decl_id),
                    BindingSnap {
                        mode: b.mode,
                        state: b.state,
                        moved_fields: b.moved_fields.iter().cloned().collect(),
                    },
                );
            }
        }
        snap
    }

    fn snapshot_loop_states(&self) -> HashMap<(String, NodeId), BindingSnap> {
        let mut snap = HashMap::new();
        for (name, stack) in &self.vars {
            if let Some(b) = stack.last() {
                if matches!(b.mode, Mode::Lin | Mode::Aff) {
                    snap.insert(
                        (name.clone(), b.decl_id),
                        BindingSnap {
                            mode: b.mode,
                            state: b.state,
                            moved_fields: b.moved_fields.iter().cloned().collect(),
                        },
                    );
                }
            }
        }
        snap
    }

    fn verify_loop_invariance(&mut self, pre: &HashMap<(String, NodeId), BindingSnap>, span: Span) {
        for ((name, decl_id), pre_snap) in pre {
            if let Some(b) = self.lookup_var(name) {
                let cur_moved: BTreeSet<String> = b.moved_fields.iter().cloned().collect();
                if b.decl_id == *decl_id
                    && (b.state != pre_snap.state || cur_moved != pre_snap.moved_fields)
                {
                    if pre_snap.mode == Mode::Lin {
                        self.diag(
                            "E_LIN_LEAK",
                            format!(
                                "loop body/condition changes linear state of outer binding `{}` without restoring it",
                                name
                            ),
                            span,
                            Some(*decl_id),
                        );
                    } else if pre_snap.mode == Mode::Aff {
                        self.diag(
                            "E_USE_AFTER_MOVE",
                            format!(
                                "loop body moves outer affine binding `{}` without restoring it",
                                name
                            ),
                            span,
                            Some(*decl_id),
                        );
                    }
                }
            }
        }
    }

    fn restore_binding_states(&mut self, snap: &HashMap<(String, NodeId), BindingSnap>) {
        for (name, stack) in &mut self.vars {
            if let Some(b) = stack.last_mut() {
                if let Some(st) = snap.get(&(name.clone(), b.decl_id)) {
                    b.state = st.state;
                    b.moved_fields = st.moved_fields.iter().cloned().collect();
                }
            }
        }
    }

    fn merge_two_branch_states(
        &mut self,
        pre: &HashMap<(String, NodeId), BindingSnap>,
        a: &HashMap<(String, NodeId), BindingSnap>,
        b: &HashMap<(String, NodeId), BindingSnap>,
        span: Span,
        branch_node: NodeId,
        df_plans: &mut Vec<DropFlagPlan>,
    ) {
        self.merge_multi_branch_states(pre, &[a.clone(), b.clone()], span, branch_node, df_plans);
    }

    fn merge_multi_branch_states(
        &mut self,
        pre: &HashMap<(String, NodeId), BindingSnap>,
        posts: &[HashMap<(String, NodeId), BindingSnap>],
        span: Span,
        branch_node: NodeId,
        df_plans: &mut Vec<DropFlagPlan>,
    ) {
        for ((name, decl_id), pre_snap) in pre {
            let mode = pre_snap.mode;
            let snaps: Vec<&BindingSnap> = posts
                .iter()
                .filter_map(|p| p.get(&(name.clone(), *decl_id)))
                .collect();
            if snaps.is_empty() {
                continue;
            }
            let first = snaps[0];
            let all_same = snaps
                .iter()
                .all(|s| s.state == first.state && s.moved_fields == first.moved_fields);
            let mut union_moved: HashSet<String> = HashSet::new();
            for s in &snaps {
                union_moved.extend(s.moved_fields.iter().cloned());
            }
            let (merged_state, merged_moved) = if all_same {
                (first.state, first.moved_fields.iter().cloned().collect())
            } else if mode == Mode::Lin {
                self.diag(
                    "E_LIN_BRANCH_MISMATCH",
                    format!(
                        "linear binding `{}` has inconsistent consumption across control-flow branches",
                        name
                    ),
                    span,
                    Some(branch_node),
                );
                (BindingState::Moved, union_moved)
            } else if mode == Mode::Aff {
                if let Some(vm) = self.lookup_var_mut(name) {
                    if vm.decl_id == *decl_id {
                        vm.needs_drop_flag = true;
                    }
                }
                df_plans.push(DropFlagPlan {
                    binding_id: *decl_id,
                    name: name.clone(),
                    needs_flag: true,
                });
                (BindingState::MaybeMoved, union_moved)
            } else {
                (first.state, first.moved_fields.iter().cloned().collect())
            };

            if let Some(vm) = self.lookup_var_mut(name) {
                if vm.decl_id == *decl_id {
                    vm.state = merged_state;
                    vm.moved_fields = merged_moved;
                }
            }
        }
    }
}

fn type_contains_ref_or_region(ty: &HirType) -> bool {
    match ty {
        HirType::Ref { .. } | HirType::MutRef { .. } | HirType::RefSlice { .. } => true,
        HirType::Fn { region, .. } => region.is_some(),
        HirType::Tensor { region, .. } => region.is_some(),
        HirType::Array { elem, .. } => type_contains_ref_or_region(elem),
        HirType::Tuple(ts) => ts.iter().any(type_contains_ref_or_region),
        HirType::Struct { fields, .. } => {
            fields.iter().any(|(_, t, _)| type_contains_ref_or_region(t))
        }
        HirType::SoaTable { region, fields, .. } => {
            region.is_some() || fields.iter().any(|(_, t, _, _)| type_contains_ref_or_region(t))
        }
        HirType::Enum { variants, .. } => variants
            .iter()
            .any(|(_, ps)| ps.iter().any(type_contains_ref_or_region)),
        _ => false,
    }
}

fn collect_type_param_subst(
    tpl: &HirType,
    actual: &HirType,
    subst: &mut HashMap<String, HirType>,
) {
    match (tpl, actual) {
        (HirType::TypeParam { name, .. }, _) => {
            subst.entry(name.clone()).or_insert_with(|| actual.clone());
        }
        (HirType::Ref { inner: ti, .. }, HirType::Ref { inner: ai, .. })
        | (HirType::MutRef { inner: ti, .. }, HirType::MutRef { inner: ai, .. })
        | (HirType::Ptr { inner: ti, .. }, HirType::Ptr { inner: ai, .. })
        | (HirType::Array { elem: ti, .. }, HirType::Array { elem: ai, .. })
        | (HirType::Slice { elem: ti }, HirType::Slice { elem: ai })
        | (HirType::RefSlice { elem: ti, .. }, HirType::RefSlice { elem: ai, .. })
        | (HirType::Slice { elem: ti }, HirType::RefSlice { elem: ai, .. })
        | (HirType::RefSlice { elem: ti, .. }, HirType::Slice { elem: ai })
        | (HirType::Tensor { elem: ti, .. }, HirType::Tensor { elem: ai, .. })
        | (HirType::Mps { elem: ti }, HirType::Mps { elem: ai }) => {
            collect_type_param_subst(ti, ai, subst);
        }
        (HirType::Tuple(ts), HirType::Tuple(as_)) if ts.len() == as_.len() => {
            for (t, a) in ts.iter().zip(as_.iter()) {
                collect_type_param_subst(t, a, subst);
            }
        }
        (
            HirType::Struct {
                name: tn,
                fields: tf,
                ..
            },
            HirType::Struct {
                name: an,
                fields: af,
                ..
            },
        ) if tn == an && tf.len() == af.len() => {
            for ((_, ft, _), (_, fa, _)) in tf.iter().zip(af.iter()) {
                collect_type_param_subst(ft, fa, subst);
            }
        }
        (
            HirType::Enum {
                name: tn,
                variants: tv,
                ..
            },
            HirType::Enum {
                name: an,
                variants: av,
                ..
            },
        ) if tn == an && tv.len() == av.len() => {
            for ((_, vt), (_, va)) in tv.iter().zip(av.iter()) {
                for (pt, pa) in vt.iter().zip(va.iter()) {
                    collect_type_param_subst(pt, pa, subst);
                }
            }
        }
        (
            HirType::Fn {
                params: tp,
                ret: tr,
                ..
            },
            HirType::Fn {
                params: ap,
                ret: ar,
                ..
            },
        ) if tp.len() == ap.len() => {
            for (pt, pa) in tp.iter().zip(ap.iter()) {
                collect_type_param_subst(pt, pa, subst);
            }
            collect_type_param_subst(tr, ar, subst);
        }
        _ => {}
    }
}

fn substitute_type_params(ty: &HirType, subst: &HashMap<String, HirType>) -> HirType {
    match ty {
        HirType::TypeParam { name, .. } => subst.get(name).cloned().unwrap_or_else(|| ty.clone()),
        HirType::Ref { region, inner } => HirType::Ref {
            region: *region,
            inner: Box::new(substitute_type_params(inner, subst)),
        },
        HirType::MutRef { region, inner } => HirType::MutRef {
            region: *region,
            inner: Box::new(substitute_type_params(inner, subst)),
        },
        HirType::Ptr { is_mut, inner } => HirType::Ptr {
            is_mut: *is_mut,
            inner: Box::new(substitute_type_params(inner, subst)),
        },
        HirType::Array { elem, len } => HirType::Array {
            elem: Box::new(substitute_type_params(elem, subst)),
            len: *len,
        },
        HirType::Slice { elem } => HirType::Slice {
            elem: Box::new(substitute_type_params(elem, subst)),
        },
        HirType::RefSlice {
            elem,
            region,
            table_id,
            col,
            is_mut,
        } => HirType::RefSlice {
            elem: Box::new(substitute_type_params(elem, subst)),
            region: *region,
            table_id: *table_id,
            col: col.clone(),
            is_mut: *is_mut,
        },
        HirType::Tensor { elem, rank, region } => HirType::Tensor {
            elem: Box::new(substitute_type_params(elem, subst)),
            rank: *rank,
            region: *region,
        },
        HirType::Mps { elem } => HirType::Mps {
            elem: Box::new(substitute_type_params(elem, subst)),
        },
        HirType::Tuple(ts) => {
            HirType::Tuple(ts.iter().map(|t| substitute_type_params(t, subst)).collect())
        }
        HirType::Struct { name, mode, fields } => {
            let sfields: Vec<(String, HirType, bool)> = fields
                .iter()
                .map(|(n, t, p)| (n.clone(), substitute_type_params(t, subst), *p))
                .collect();
            let smode = sfields.iter().fold(Mode::Copy, |m, (_, t, _)| mode_sup(m, t.mode()));
            HirType::Struct {
                name: name.clone(),
                mode: if *mode == Mode::Lin { Mode::Lin } else { smode },
                fields: sfields,
            }
        }
        HirType::SoaTable {
            name,
            mode,
            fields,
            region,
        } => {
            let sfields: Vec<(String, HirType, bool, bool)> = fields
                .iter()
                .map(|(n, t, p, c)| (n.clone(), substitute_type_params(t, subst), *p, *c))
                .collect();
            HirType::SoaTable {
                name: name.clone(),
                mode: *mode,
                fields: sfields,
                region: *region,
            }
        }
        HirType::Enum {
            name,
            mode,
            variants,
        } => {
            let svariants: Vec<(String, Vec<HirType>)> = variants
                .iter()
                .map(|(vn, ps)| {
                    (
                        vn.clone(),
                        ps.iter().map(|p| substitute_type_params(p, subst)).collect(),
                    )
                })
                .collect();
            let smode = svariants
                .iter()
                .flat_map(|(_, ps)| ps.iter())
                .fold(Mode::Copy, |m, t| mode_sup(m, t.mode()));
            HirType::Enum {
                name: name.clone(),
                mode: if *mode == Mode::Lin { Mode::Lin } else { smode },
                variants: svariants,
            }
        }
        HirType::Fn {
            region,
            mode,
            params,
            ret,
        } => HirType::Fn {
            region: *region,
            mode: *mode,
            params: params
                .iter()
                .map(|p| substitute_type_params(p, subst))
                .collect(),
            ret: Box::new(substitute_type_params(ret, subst)),
        },
        other => other.clone(),
    }
}

fn attach_region(ty: HirType, reg: Option<RegionId>) -> HirType {
    match ty {
        HirType::Ref { inner, .. } => HirType::Ref { region: reg, inner },
        HirType::MutRef { inner, .. } => HirType::MutRef { region: reg, inner },
        HirType::RefSlice {
            elem,
            table_id,
            col,
            is_mut,
            ..
        } => HirType::RefSlice {
            elem,
            region: reg,
            table_id,
            col,
            is_mut,
        },
        HirType::Tensor { elem, rank, .. } => HirType::Tensor {
            elem,
            rank,
            region: reg,
        },
        HirType::SoaTable {
            name, mode, fields, ..
        } => HirType::SoaTable {
            name,
            mode,
            fields,
            region: reg,
        },
        HirType::Fn {
            mode,
            params,
            ret,
            ..
        } => HirType::Fn {
            region: reg,
            mode,
            params,
            ret,
        },
        HirType::Tuple(ts) => HirType::Tuple(
            ts.into_iter()
                .map(|t| attach_region(t, reg))
                .collect(),
        ),
        other => other,
    }
}

#[derive(Clone, Default)]
struct ParIndexEnv {
    bounds: HashMap<String, Option<Expr>>,
    defs: HashMap<String, Expr>,
    locals_snap: HashSet<String>,
}

#[derive(Clone)]
struct ParPartition {
    par_shift: Option<(bool, Expr)>,
    strides: Vec<Expr>,
    outer_off: Option<(bool, Expr)>,
}

fn opt_signed_expr_eq(a: &Option<(bool, Expr)>, b: &Option<(bool, Expr)>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some((sa, ea)), Some((sb, eb))) => sa == sb && expr_structurally_eq(ea, eb),
        _ => false,
    }
}

fn par_partition_eq(a: &ParPartition, b: &ParPartition) -> bool {
    opt_signed_expr_eq(&a.par_shift, &b.par_shift)
        && opt_signed_expr_eq(&a.outer_off, &b.outer_off)
        && a.strides.len() == b.strides.len()
        && a.strides
            .iter()
            .zip(b.strides.iter())
            .all(|(x, y)| expr_structurally_eq(x, y))
}

fn is_pure_par_index_arith(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Literal(Literal::Int { .. }) => true,
        ExprKind::Path(p) => p.segments.len() == 1,
        ExprKind::Binary { op, lhs, rhs } => {
            matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul)
                && is_pure_par_index_arith(lhs)
                && is_pure_par_index_arith(rhs)
        }
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        }
        | ExprKind::Cast { expr, .. } => is_pure_par_index_arith(expr),
        _ => false,
    }
}

fn expand_par_index_expr(e: &Expr, defs: &HashMap<String, Expr>, depth: usize) -> Expr {
    if depth >= 16 || defs.is_empty() {
        return e.clone();
    }
    match &e.kind {
        ExprKind::Path(p) if p.segments.len() == 1 => {
            if let Some(def) = defs.get(&p.segments[0]) {
                expand_par_index_expr(def, defs, depth + 1)
            } else {
                e.clone()
            }
        }
        ExprKind::Binary { op, lhs, rhs } => Expr {
            id: e.id,
            span: e.span,
            kind: ExprKind::Binary {
                op: *op,
                lhs: Box::new(expand_par_index_expr(lhs, defs, depth + 1)),
                rhs: Box::new(expand_par_index_expr(rhs, defs, depth + 1)),
            },
        },
        ExprKind::Unary { op, expr } => Expr {
            id: e.id,
            span: e.span,
            kind: ExprKind::Unary {
                op: *op,
                expr: Box::new(expand_par_index_expr(expr, defs, depth + 1)),
            },
        },
        ExprKind::Cast { expr, ty } => Expr {
            id: e.id,
            span: e.span,
            kind: ExprKind::Cast {
                expr: Box::new(expand_par_index_expr(expr, defs, depth + 1)),
                ty: ty.clone(),
            },
        },
        ExprKind::Range {
            start,
            end,
            inclusive,
        } => Expr {
            id: e.id,
            span: e.span,
            kind: ExprKind::Range {
                start: Box::new(expand_par_index_expr(start, defs, depth + 1)),
                end: Box::new(expand_par_index_expr(end, defs, depth + 1)),
                inclusive: *inclusive,
            },
        },
        _ => e.clone(),
    }
}

fn expr_structurally_eq(a: &Expr, b: &Expr) -> bool {
    match (&a.kind, &b.kind) {
        (ExprKind::Path(pa), ExprKind::Path(pb)) => pa.segments == pb.segments,
        (ExprKind::Literal(la), ExprKind::Literal(lb)) => la == lb,
        (
            ExprKind::Binary {
                op: oa,
                lhs: la,
                rhs: ra,
            },
            ExprKind::Binary {
                op: ob,
                lhs: lb,
                rhs: rb,
            },
        ) => oa == ob && expr_structurally_eq(la, lb) && expr_structurally_eq(ra, rb),
        (
            ExprKind::Unary {
                op: oa,
                expr: ia,
            },
            ExprKind::Unary {
                op: ob,
                expr: ib,
            },
        ) => oa == ob && expr_structurally_eq(ia, ib),
        (ExprKind::Cast { expr: ia, .. }, ExprKind::Cast { expr: ib, .. }) => {
            expr_structurally_eq(ia, ib)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use phase_lexer::tokenize;
    use phase_parser::parse_program;

    fn check(src: &str) -> Result<TypedHir, Vec<TypeDiag>> {
        let toks = tokenize(0, src).expect("lex");
        let prog = parse_program(&toks).expect("parse");
        check_program(&prog)
    }

    fn has_code(res: Result<TypedHir, Vec<TypeDiag>>, code: &str) -> bool {
        match res {
            Ok(_) => false,
            Err(diags) => diags.iter().any(|d| d.code == code),
        }
    }

    #[test]
    fn test_check_all_five_examples() {
        let files = [
            include_str!("../../../examples/side_by_side/01_parallel_reduce/phase.ph"),
            include_str!("../../../examples/side_by_side/02_matmul_tile/phase.ph"),
            include_str!("../../../examples/side_by_side/03_graph_pagerank/phase.ph"),
            include_str!("../../../examples/side_by_side/04_mps_autodiff/phase.ph"),
            include_str!("../../../examples/side_by_side/05_vqe_hybrid/phase.ph"),
        ];
        for (i, src) in files.iter().enumerate() {
            check(src).unwrap_or_else(|e| panic!("example {} failed HIR check: {:?}", i + 1, e));
        }
    }

    #[test]
    fn test_negative_use_after_move_and_lin_leak() {
        let uam = check(
            r#"
fn bad_move(q: qbit) -> bool {
    let a = measure(q)
    let b = measure(q)
    a && b
}
"#,
        );
        assert!(has_code(uam, "E_USE_AFTER_MOVE"));

        let leak = check(
            r#"
fn bad_leak() {
    let q = qreg<2>()
}
"#,
        );
        assert!(has_code(leak, "E_LIN_LEAK"));
    }

    #[test]
    fn test_negative_quantum_clone_and_shared_borrow() {
        let qclone = check(
            r#"
fn bad_dup(q: qbit) -> (bool, bool) {
    let q2 = dup(q)
    (measure(q), measure(q2))
}
"#,
        );
        assert!(has_code(qclone, "E_QUANTUM_CLONE"));

        let qborrow = check(
            r#"
fn bad_borrow(q: qbit) -> bool {
    let r = &q
    measure(q)
}
"#,
        );
        assert!(has_code(qborrow, "E_QUANTUM_SHARED_BORROW"));
    }

    #[test]
    fn test_negative_lin_branch_mismatch_and_aff_drop_flag() {
        let lin_mismatch = check(
            r#"
fn bad_branch(q: qbit, flag: bool) {
    if flag {
        measure(q)
    }
}
"#,
        );
        assert!(has_code(lin_mismatch, "E_LIN_BRANCH_MISMATCH"));

        // Divergent `aff` branch move is VALID and produces a drop flag!
        let aff_branch = check(
            r#"
fn ok_aff_branch(flag: bool) {
    region r {
        let t = tensor<f64>[4](0.0)
        if flag {
            drop(t)
        }
    }
}
"#,
        )
        .expect("divergent aff move should pass with drop flag");
        assert!(!aff_branch.drop_flags.is_empty());
    }

    #[test]
    fn test_reassignment_lin_and_aff() {
        // Overwriting Owned lin is E_LIN_LEAK
        let overwrite_owned_lin = check(
            r#"
fn bad_redef() {
    let mut q = qreg<2>()
    q = qreg<2>()
    measure_all(q)
}
"#,
        );
        assert!(has_code(overwrite_owned_lin, "E_LIN_LEAK"));

        // Overwriting Moved lin re-establishes Owned cleanly
        check(
            r#"
fn ok_redef() -> [bool; 2] {
    let mut q = qreg<2>()
    let _a = measure_all(q)
    q = qreg<2>()
    measure_all(q)
}
"#,
        )
        .expect("overwriting moved lin is valid");
    }

    #[test]
    fn test_negative_region_escape_and_no_active_region() {
        let escape = check(
            r#"
fn bad_escape(n: usize) -> &mut [f64] {
    region r {
        alloc<f64>(n) in r
    }
}
"#,
        );
        assert!(has_code(escape, "E_REGION_ESCAPE"));

        let lin_alloc = check(
            r#"
fn bad_lin_alloc(n: usize) {
    region r {
        let _x = alloc<qbit>(n) in r
    }
}
"#,
        );
        assert!(has_code(lin_alloc, "E_LIN_IN_REGION_ALLOC"));

        let grad_no_region = check(
            r#"
fn bad_grad(a: &mut tensor<f64>[4]) {
    let (_e, _ga) = grad(|x| 0.0, a)
}
"#,
        );
        assert!(has_code(grad_no_region, "E_NO_ACTIVE_REGION"));
    }

    #[test]
    fn test_negative_borrow_alias_and_dynamic_qreg() {
        let alias = check(
            r#"
fn bad_alias(mut q: qreg<2>, i: usize, j: usize) {
    cnot(&mut q[0], &mut q[0])
    measure_all(q)
}
"#,
        );
        assert!(has_code(alias, "E_BORROW_ALIAS"));

        let persistent_alias = check(
            r#"
fn bad_persist(mut x: f64) {
    let r1 = &mut x
    let r2 = &mut x
}
"#,
        );
        assert!(has_code(persistent_alias, "E_BORROW_ALIAS"));

        // Dynamic single-call `&mut q[i], &mut q[j]` is allowed and records a runtime check!
        let dyn_q = check(
            r#"
fn ok_dyn_cnot(mut q: qreg<4>, i: usize, j: usize) -> [bool; 4] {
    cnot(&mut q[i], &mut q[j])
    measure_all(q)
}
"#,
        )
        .expect("dynamic single-call cnot allowed");
        assert!(!dyn_q.dynamic_qreg_checks.is_empty());
    }

    #[test]
    fn test_negative_par_alias() {
        let cross_read = check(
            r#"
fn bad_par_cross(a: &mut [f64], n: usize) {
    par for i in 0..n {
        let x = a[(i + 1) % n]
        a[i] = x
    }
}
"#,
        );
        assert!(has_code(cross_read, "E_PAR_ALIAS"));

        let non_inj = check(
            r#"
fn bad_par_const(a: &mut [f64], n: usize) {
    par for i in 0..n {
        a[0] = 1.0
    }
}
"#,
        );
        assert!(has_code(non_inj, "E_PAR_ALIAS"));
    }

    #[test]
    fn test_early_exit_cleanup_and_closure_modes() {
        // Early return with unconsumed lin -> E_LIN_LEAK
        let early_leak = check(
            r#"
fn bad_early_ret(flag: bool) -> i32 {
    let q = qreg<2>()
    if flag {
        return 1
    }
    measure_all(q)
    0
}
"#,
        );
        assert!(has_code(early_leak, "E_LIN_LEAK"));

        // Early return inside region records aff drop + region exit
        let early_ok = check(
            r#"
fn ok_early_ret(flag: bool) -> f64 {
    region r {
        let t = tensor<f64>[4](0.0)
        if flag {
            return 1.0
        }
        0.0
    }
}
"#,
        )
        .expect("early return inside region with aff binding succeeds");
        assert!(early_ok.scope_exits.values().any(|p| !p.exited_regions.is_empty() && !p.aff_drops.is_empty()));

        // Moved aff closure -> Mode::Aff (not Lin!)
        let aff_closure = check(
            r#"
fn ok_aff_closure() {
    region r {
        let t = tensor<f64>[4](0.0)
        let f = || drop(t)
    }
}
"#,
        )
        .expect("uncalled aff closure auto-drops without E_LIN_LEAK");
        assert!(aff_closure.closure_captures.values().all(|c| c.closure_mode == Mode::Aff));

        // Moved lin closure -> Mode::Lin (leaks if uncalled!)
        let lin_closure_leak = check(
            r#"
fn bad_lin_closure(q: qbit) {
    let f = || measure(q)
}
"#,
        );
        assert!(has_code(lin_closure_leak, "E_LIN_LEAK"));

        // Early break inside loop with unconsumed lin -> E_LIN_LEAK
        let break_leak = check(
            r#"
fn bad_break(flag: bool) {
    for i in 0..4 {
        let q = qreg<2>()
        if flag {
            break
        }
        measure_all(q)
    }
}
"#,
        );
        assert!(has_code(break_leak, "E_LIN_LEAK"));

        // Loop body consuming outer lin -> E_LIN_LEAK
        let loop_outer_lin = check(
            r#"
fn bad_loop_lin(q: qbit) {
    for i in 0..2 {
        measure(q)
    }
}
"#,
        );
        assert!(has_code(loop_outer_lin, "E_LIN_LEAK"));

        // Explicit dup on tensor inside region succeeds; outside region fails with E_NO_ACTIVE_REGION
        check(
            r#"
fn ok_dup() {
    region r {
        let t = tensor<f64>[4](0.0)
        let _t2 = dup(t)
    }
}
"#,
        )
        .expect("dup inside region succeeds");

        let dup_no_region = check(
            r#"
fn bad_dup_region(t: tensor<f64>[4]) {
    let _t2 = dup(t)
}
"#,
        );
        assert!(has_code(dup_no_region, "E_NO_ACTIVE_REGION"));
    }

    #[test]
    fn test_adversarial_wildcard_field_index_and_builtins() {
        assert!(has_code(check("fn f() { let _ = qreg<2>() }"), "E_LIN_LEAK"));
        assert!(has_code(check("fn f() { qreg<2>()\n let _x = 1 }"), "E_LIN_LEAK"));
        assert!(has_code(
            check("fn f() { let (a, _) = (qreg<2>(), qreg<2>())\n let _r = measure_all(a) }"),
            "E_LIN_LEAK"
        ));

        let r_field = check(
            r#"
lin struct QPair { a: qbit, b: qbit }
fn f(p: QPair) -> (bool, bool) {
    let q1 = p.a
    let q2 = p.a
    drop(p)
    (measure(q1), measure(q2))
}
"#,
        );
        assert!(r_field.is_err());

        let r_idx = check(
            r#"
fn f(q: qreg<2>) -> (bool, bool) {
    let q1 = q[0]
    let q2 = q[0]
    let _r = measure_all(q)
    (measure(q1), measure(q2))
}
"#,
        );
        assert!(r_idx.is_err());

        assert!(has_code(check("fn f() { h(123) }"), "E_TYPE_MISMATCH"));
        assert!(has_code(check("fn f(mut q: qreg<2>) { cnot(q[0], q[1])\n measure_all(q) }"), "E_QUANTUM_CLONE"));
        assert!(has_code(check("fn f(mut q: qreg<2>) -> bool { let r = measure(&mut q[0])\n measure_all(q)\n r }"), "E_TYPE_MISMATCH"));
    }

    #[test]
    fn test_adversarial_while_cond_generics_closures_and_diverging_if() {
        assert!(has_code(check("fn f(q: qbit) { while measure(q) {} }"), "E_LIN_LEAK"));
        assert!(has_code(
            check("struct Box<T> { v: T }\nfn f() { let b = Box(qreg<2>()) }"),
            "E_LIN_LEAK"
        ));
        assert!(has_code(
            check("struct FnBox { f: fn() -> bool }\nfn f(q: qbit) { let g = || measure(q)\n let b = FnBox(g) }"),
            "E_MODE_MISMATCH"
        ));
        assert!(has_code(
            check("fn f(mut q: qbit, flag: bool) { for i in 0..2 { measure(q)\n if flag { continue } } }"),
            "E_LIN_LEAK"
        ));
        // Valid diverging `if`
        check(
            r#"
fn f(q: qbit, flag: bool) -> bool {
    if flag {
        return measure(q)
    }
    measure(q)
}
"#,
        )
        .expect("diverging if is sound");
    }

    #[test]
    fn test_adversarial_region_escapes_and_borrows() {
        assert!(has_code(
            check("fn bad() -> tensor<f64>[4] { region r { let t = tensor<f64>[4](42.0)\n t } }"),
            "E_REGION_ESCAPE"
        ));
        assert!(has_code(
            check("fn id(x: &f64) -> &f64 { x }\nfn bad() -> &f64 { region r { let a = alloc<f64>(4) in r\n id(&a[0]) } }"),
            "E_REGION_ESCAPE"
        ));
        assert!(has_code(
            check("struct RefBox { p: &f64 }\nfn bad() -> RefBox { region r { let a = alloc<f64>(4) in r\n RefBox(&a[0]) } }"),
            "E_REGION_ESCAPE"
        ));
        assert!(has_code(
            check("enum OptRef { None, Some(&f64) }\nfn bad() -> OptRef { region r { let a = alloc<f64>(4) in r\n OptRef::Some(&a[0]) } }"),
            "E_REGION_ESCAPE"
        ));
        assert!(has_code(
            check("fn bad() -> fn() -> f64 { region r { let a = alloc<f64>(4) in r\n || a[0] } }"),
            "E_REGION_ESCAPE"
        ));

        // Borrow aliasing through local borrow var + non-quantum dynamic disjoint check
        assert!(has_code(
            check("fn take(a: &mut f64, b: &f64) {}\nfn bad(mut x: f64) { let r = &mut x\n take(r, &x) }"),
            "E_BORROW_ALIAS"
        ));
        assert!(has_code(
            check("fn move_while_borrowed(mut q: qreg<2>) { let r = &mut q\n measure_all(q) }"),
            "E_BORROW_ALIAS"
        ));
        assert!(has_code(
            check("fn swap(a: &mut f64, b: &mut f64) {}\nfn bad(mut arr: [f64; 3]) { swap(&mut arr[1], &mut arr[1]) }"),
            "E_BORROW_ALIAS"
        ));

        let dyn_arr = check(
            "fn swap(a: &mut f64, b: &mut f64) {}\nfn ok(mut arr: [f64; 3], i: usize, j: usize) { swap(&mut arr[i], &mut arr[j]) }",
        )
        .expect("dynamic slice elem borrows recorded");
        assert!(!dyn_arr.dynamic_disjoint_checks.is_empty());
    }

    #[test]
    fn test_adversarial_par_for_and_par_block_races() {
        assert!(has_code(
            check("fn f(a: &mut [f64], n: usize) { par for i in 0..n { a[i * 0] = 1.0 } }"),
            "E_PAR_ALIAS"
        ));
        assert!(has_code(
            check("fn f(a: &mut [f64], n: usize) { par for i in 0..n { for j in 0..n { a[i + j] = 1.0 } } }"),
            "E_PAR_ALIAS"
        ));
        assert!(has_code(
            check("fn f(a: &mut [f64], n: usize) { par for i in 0..n { let c = 0usize - i\n a[i + c] = 1.0 } }"),
            "E_PAR_ALIAS"
        ));
        assert!(has_code(
            check("fn set_elem(s: &mut [f64], idx: usize, v: f64) { s[idx] = v }\nfn f(a: &mut [f64], n: usize) { par for i in 0..n { set_elem(a, 0usize, 1.0) } }"),
            "E_PAR_ALIAS"
        ));
        assert!(has_code(
            check("fn f(mut x: f64) { par { x = 1.0\n x = 2.0 } }"),
            "E_PAR_ALIAS"
        ));
        // `c[i * stride + j]` must be rejected unless `stride > 0` AND `0 <= j < stride` are statically proven.
        assert!(has_code(
            check("fn f(c: &mut [f64], m: usize, stride: usize, j: usize) { par for i in 0..m { c[i * stride + j] = 1.0 } }"),
            "E_PAR_ALIAS"
        ));
        assert!(has_code(
            check("fn f(c: &mut [f64], m: usize, stride: usize) { par for i in 0..m { c[i * stride + 0usize] = 1.0 } }"),
            "E_PAR_ALIAS"
        ));
        assert!(has_code(
            check("fn f(c: &mut [f64], m: usize, j: usize) { par for i in 0..m { c[i * 4usize + j] = 1.0 } }"),
            "E_PAR_ALIAS"
        ));
        assert!(has_code(
            check("fn f(c: &mut [f64], m: usize) { par for i in 0..m { c[i * 4usize + 5usize] = 1.0 } }"),
            "E_PAR_ALIAS"
        ));
        assert!(has_code(
            check("fn f(c: &mut [f64], m: usize, j: usize) { par for i in 0..m { c[i * 0usize + j] = 1.0 } }"),
            "E_PAR_ALIAS"
        ));
        assert!(has_code(
            check("fn f(c: &mut [f64], m: usize, stride: usize, other: usize) { par for i in 0..m { for j in 0..other { c[i * stride + j] = 1.0 } } }"),
            "E_PAR_ALIAS"
        ));
        // Outer `j` after an earlier `for j in 0..stride {}` must not reuse the inner loop bound.
        assert!(has_code(
            check("fn f(c: &mut [f64], m: usize, stride: usize, j: usize) { par for i in 0..m { for j in 0..stride {}\n c[i * stride + j] = 1.0 } }"),
            "E_PAR_ALIAS"
        ));
        // Valid proven `c[i * stride + j]` cases: `for j in 0..stride` and `0 <= const_j < const_stride`.
        assert!(
            check("fn f(c: &mut [f64], m: usize, stride: usize) { par for i in 0..m { for j in 0..stride { c[i * stride + j] = 1.0 } } }")
                .is_ok()
        );
        assert!(
            check("fn f(c: &mut [f64], m: usize) { par for i in 0..m { c[i * 4usize + 2usize] = 1.0 } }")
                .is_ok()
        );
    }

    #[test]
    fn test_adversarial_round2_fixes() {
        // 1. Branch `moved_fields` state
        assert!(has_code(
            check(
                "lin struct QPair { a: qbit, b: qbit }\nfn f(p: QPair, flag: bool) -> bool {\n  if flag { let _ra = measure(p.a) }\n  measure(p.b)\n}",
            ),
            "E_LIN_BRANCH_MISMATCH"
        ));
        check(
            "lin struct QPair { a: qbit, b: qbit }\nfn f(p: QPair, flag: bool) -> (bool, bool) {\n  let qa = if flag { p.a } else { p.a }\n  let qb = p.b\n  (measure(qa), measure(qb))\n}",
        )
        .expect("consistent field move across both branches must pass");

        // 2. `par for` colliding multi-write & local `&mut` alias
        assert!(has_code(
            check("fn f(a: &mut [f64], n: usize) { par for i in 0..n { a[i] = 1.0\n a[i + 1usize] = 2.0 } }"),
            "E_PAR_ALIAS"
        ));
        assert!(has_code(
            check("fn f(c: &mut [f64], n: usize) { par for i in 0..n { c[i] = c[i + 1usize]\n c[i + 1usize] = 2.0 } }"),
            "E_PAR_ALIAS"
        ));
        assert!(has_code(
            check("fn f(c: &mut [f64], n: usize) { par for i in 0..n { for j in 0..4usize { c[i * 4usize + j] = 1.0 }\n c[(i + 1usize) * 4usize] = 2.0 } }"),
            "E_PAR_ALIAS"
        ));
        assert!(has_code(
            check("fn f(a: &mut [f64], n: usize) { par for i in 0..n { let r = &mut a[0]\n let r2 = &mut *r\n *r2 = 1.0 } }"),
            "E_PAR_ALIAS"
        ));

        // 3. Mutable reborrow `&mut *r1` exclusivity
        assert!(has_code(
            check("fn swap(a: &mut f64, b: &mut f64) {}\nfn bad(mut x: f64) { let r1 = &mut x\n let r2 = &mut *r1\n swap(r1, r2) }"),
            "E_BORROW_ALIAS"
        ));
        assert!(has_code(
            check("fn swap(a: &mut f64, b: &mut f64) {}\nfn bad(r1: &mut f64) { let r2 = &mut *r1\n swap(r1, r2) }"),
            "E_BORROW_ALIAS"
        ));

        // 4. Generic function `fn id<T>(x: T) -> T` region/type substitution
        assert!(has_code(
            check("fn id<T>(x: T) -> T { x }\nfn bad() -> &f64 { region r { let a = alloc<f64>(4) in r\n id(&a[0]) } }"),
            "E_REGION_ESCAPE"
        ));

        // 5. Closure parameter & return type inference (`body` + `call site`)
        let clos_src = "fn main() { let f = |x| x + 0.5\n print_f64(f(1.5)) }";
        let toks = phase_lexer::tokenize(0, clos_src).unwrap();
        let prog = phase_parser::parse_program(&toks).unwrap();
        let hir = check_program(&prog).expect("closure body+call inference passes");
        let (closure_id, param_id) = match &prog.items[0].body {
            ItemBody::Fn(f) => match &f.body.stmts[0] {
                Stmt::Tail(TailStmt::Let { init, .. }) => match &init.kind {
                    ExprKind::Closure { params, .. } => (init.id, params[0].id),
                    other => panic!("expected closure, got {other:?}"),
                },
                other => panic!("expected let, got {other:?}"),
            },
            other => panic!("expected fn, got {other:?}"),
        };
        assert_eq!(hir.node_types.get(&param_id), Some(&HirType::Float(64)));
        assert_eq!(
            hir.node_types.get(&closure_id),
            Some(&HirType::Fn {
                region: None,
                mode: Mode::Copy,
                params: vec![HirType::Float(64)],
                ret: Box::new(HirType::Float(64)),
            })
        );

        let id_clos_src = "fn main() { let id = |x| x\n print_f64(id(1.5)) }";
        let toks2 = phase_lexer::tokenize(0, id_clos_src).unwrap();
        let prog2 = phase_parser::parse_program(&toks2).unwrap();
        let hir2 = check_program(&prog2).expect("closure call-site inference passes");
        let (cid2, pid2) = match &prog2.items[0].body {
            ItemBody::Fn(f) => match &f.body.stmts[0] {
                Stmt::Tail(TailStmt::Let { init, .. }) => match &init.kind {
                    ExprKind::Closure { params, .. } => (init.id, params[0].id),
                    _ => unreachable!(),
                },
                _ => unreachable!(),
            },
            _ => unreachable!(),
        };
        assert_eq!(hir2.node_types.get(&pid2), Some(&HirType::Float(64)));
        assert_eq!(
            hir2.node_types.get(&cid2),
            Some(&HirType::Fn {
                region: None,
                mode: Mode::Copy,
                params: vec![HirType::Float(64)],
                ret: Box::new(HirType::Float(64)),
            })
        );
    }

    #[test]
    fn test_adversarial_round4_closure_partial_move_and_hidden_alloc() {
        // 1. Reject capturing partially-moved `lin` binding (`clone_via_closure`)
        assert!(has_code(
            check(
                "lin struct QPair { a: qbit, b: qbit }\nfn bad(p: QPair) -> (bool, bool, bool) {\n  let q1 = p.a\n  let f = || (measure(p.a), measure(p.b))\n  let (r1, r2) = f()\n  (measure(q1), r1, r2)\n}",
            ),
            "E_USE_AFTER_MOVE"
        ));
        // Also reject capturing partially-moved `BoxPair` (`aff` struct)
        assert!(has_code(
            check(
                "struct BoxPair { a: tensor<f64>[4], b: i64 }\nfn bad(bp: BoxPair) -> i64 {\n  let t = bp.a\n  let f = || bp.b\n  drop(t)\n  f()\n}",
            ),
            "E_USE_AFTER_MOVE"
        ));

        // 2. Reject `Mode::Copy` closure > 64 bytes outside `region` (`E_HIDDEN_ALLOC`)
        assert!(has_code(
            check(
                "fn bad(x1: i64, x2: i64, x3: i64, x4: i64, x5: i64, x6: i64, x7: i64, x8: i64, x9: i64) -> i64 {\n  let f = || x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9\n  f()\n}",
            ),
            "E_HIDDEN_ALLOC"
        ));
        // 8 `i64`s = 64 bytes <= 64 inline limit -> allowed outside region
        check(
            "fn ok64(x1: i64, x2: i64, x3: i64, x4: i64, x5: i64, x6: i64, x7: i64, x8: i64) -> i64 {\n  let f = || x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8\n  f()\n}",
        )
        .expect("64-byte Copy closure passes outside region");

        // 9 `i64`s inside `region r` is allowed and propagates `region_bound`
        let in_reg_src = "fn ok_in_reg(x1: i64, x2: i64, x3: i64, x4: i64, x5: i64, x6: i64, x7: i64, x8: i64, x9: i64) -> i64 {\n  region r {\n    let f = || x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9\n    f()\n  }\n}";
        let toks = phase_lexer::tokenize(0, in_reg_src).unwrap();
        let prog = phase_parser::parse_program(&toks).unwrap();
        let hir = check_program(&prog).expect(">64B Copy closure inside region passes");
        let has_region_bound_capture = hir
            .closure_captures
            .values()
            .any(|ci| ci.region_bound.is_some());
        assert!(
            has_region_bound_capture,
            ">64B Copy closure inside region must propagate region_bound"
        );

        // >64B Copy closure inside `region r` cannot escape `region r`
        assert!(has_code(
            check(
                "fn bad_escape(x1: i64, x2: i64, x3: i64, x4: i64, x5: i64, x6: i64, x7: i64, x8: i64, x9: i64) -> fn() -> i64 {\n  region r {\n    || x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9\n  }\n}",
            ),
            "E_REGION_ESCAPE"
        ));

        // B10c: Reject moving non-Copy (Aff/Lin) element out of indexed array/slice (`let t = mk_arr()[0]`)
        assert!(has_code(
            check(
                "struct BoxT { t: tensor<f64>[4] }\nfn mk_arr() -> [BoxT; 2] { [BoxT(tensor<f64>[4](1.0)), BoxT(tensor<f64>[4](2.0))] }\nfn bad() {\n  region r {\n    let t = mk_arr()[0]\n    drop(t)\n  }\n}",
            ),
            "E_USE_AFTER_MOVE"
        ));
        // Borrowing `&mk_arr()[0]` or `dup(mk_arr()[0])` inside a region remains valid
        check(
            "struct BoxT { t: tensor<f64>[4] }\nfn mk_arr() -> [BoxT; 2] { [BoxT(tensor<f64>[4](1.0)), BoxT(tensor<f64>[4](2.0))] }\nfn ok_borrow() {\n  region r {\n    let p = &mk_arr()[0]\n    let _ = p\n  }\n}",
        )
        .expect("borrowing indexed affine element must pass");
    }

    #[test]
    fn test_adversarial_s3_8b_par_callee_effects() {
        // 1. 05_vqe_hybrid (`qkernel` inside `par reduce`) and local `qreg` remain valid
        let vqe = include_str!("../../../examples/side_by_side/05_vqe_hybrid/phase.ph");
        check(vqe).expect("05_vqe_hybrid must remain valid under Option B");
        check(
            "fn ok_local_q(n: usize) -> f64 {\n  par reduce(+, 0.0) for i in 0..n {\n    let mut q = qreg<1>()\n    h(&mut q[0])\n    if measure_all(q)[0] { 1.0 } else { 0.0 }\n  }\n}",
        )
        .expect("local qreg per par iteration is allowed");

        // 2. Pure math/stateless builtins & pure user fns stay accepted in `par reduce`
        check(
            "fn pure_sq(x: f64) -> f64 { x * x }\nfn ok_pure(seed: u64, n: usize) -> f64 {\n  par reduce(+, 0.0) for i in 0..n {\n    pure_sq(abs(prng_f64(seed, i as u64) - 0.5))\n  }\n}",
        )
        .expect("prng_f64, abs, and pure user functions stay accepted");

        // 3. Reject direct or transitive un-annotated `extern "C"` FFI calls in `par for` / `par reduce`
        assert!(has_code(
            check(
                "extern \"C\" {\n  fn c_side_effect(x: f64) -> f64;\n}\nfn helper(x: f64) -> f64 { c_side_effect(x) }\nfn bad(n: usize) -> f64 {\n  par reduce(+, 0.0) for i in 0..n {\n    helper(i as f64)\n  }\n}",
            ),
            "E_PAR_IMPURE"
        ));
        assert!(has_code(
            check(
                "extern \"C\" {\n  fn c_log(x: i64);\n}\nfn bad(n: usize) {\n  par for i in 0..n { c_log(i as i64) }\n}",
            ),
            "E_PAR_IMPURE"
        ));

        // 4. Explicitly `#pure` extern "C" is allowed
        check(
            "#pure\nextern \"C\" {\n  fn c_pure_fn(x: f64) -> f64;\n}\nfn ok(n: usize) -> f64 {\n  par reduce(+, 0.0) for i in 0..n { c_pure_fn(i as f64) }\n}",
        )
        .expect("#pure extern fn is allowed in par reduce");

        // 5. Transitive writes to outer `&mut [f64]` via helper fn inside `par for` / `par reduce` rejected
        assert!(has_code(
            check(
                "fn inner_w(s: &mut [f64], idx: usize) { s[idx] = 1.0 }\nfn outer_w(s: &mut [f64], idx: usize) { inner_w(s, idx) }\nfn bad(a: &mut [f64], n: usize) {\n  par for i in 0..n { outer_w(a, 0usize) }\n}",
            ),
            "E_PAR_ALIAS"
        ));
        assert!(has_code(
            check(
                "fn outer_w(s: &mut [f64], idx: usize) { s[idx] = 1.0 }\nfn bad_red(a: &mut [f64], n: usize) -> f64 {\n  par reduce(+, 0.0) for i in 0..n {\n    outer_w(a, i)\n    1.0\n  }\n}",
            ),
            "E_PAR_ALIAS"
        ));
    }

    #[test]
    fn test_stage5_unit_return_and_binary_operand_type_checks() {
        // 1. Missing tail expression / Unit return check (`P6`)
        assert!(has_code(
            check("pub fn f(x: i64) -> i64 { x + 1; }"),
            "E_TYPE_MISMATCH"
        ));
        assert!(has_code(
            check("pub fn f(x: i64) -> i64 { return; }"),
            "E_TYPE_MISMATCH"
        ));
        assert!(has_code(
            check("pub fn f(flag: bool) -> i64 { if flag { 1 } }"),
            "E_TYPE_MISMATCH"
        ));
        // Diverging return before trailing block is valid, and explicit return value works
        check("pub fn f(x: i64) -> i64 { return x + 1; }")
            .expect("explicit return statement satisfies i64 return");
        check("pub fn f(x: i64) -> i64 { return x + 1; { let _u = 1; } }")
            .expect("diverging return followed by dead block passes");
        check("pub fn f(x: i64) { x + 1; }")
            .expect("unit function ending in semicolon passes");

        // 2. Binary operator operand type-compatibility checks
        assert!(has_code(
            check("pub fn bad(x: i64) -> i64 { x + \"bad\" }"),
            "E_TYPE_MISMATCH"
        ));
        assert!(has_code(
            check("pub fn bad(x: f64, b: bool) -> f64 { x + b }"),
            "E_TYPE_MISMATCH"
        ));
        assert!(has_code(
            check("pub fn bad(x: i64, y: f64) -> i64 { x + y }"),
            "E_TYPE_MISMATCH"
        ));
        assert!(has_code(
            check("pub fn bad(a: i64, b: bool) -> bool { a && b }"),
            "E_TYPE_MISMATCH"
        ));
        assert!(has_code(
            check("pub fn bad(x: i64, s: str) -> bool { x < s }"),
            "E_TYPE_MISMATCH"
        ));
        assert!(has_code(
            check("pub fn bad(x: f64) -> f64 { x % 2.0 }"),
            "E_TYPE_MISMATCH"
        ));
        assert!(has_code(
            check("pub fn bad(x: i64) -> i64 { let y: i64 = \"bad\"\n x }"),
            "E_TYPE_MISMATCH"
        ));
        assert!(has_code(
            check("pub fn bad(mut x: i64) -> i64 { x = \"bad\"\n x }"),
            "E_TYPE_MISMATCH"
        ));
        // Valid `return; { print_i64(999); }` parses and typechecks cleanly
        check("pub fn main() { return; { print_i64(999); } }")
            .expect("return; followed by block passes");

        // 3. Unidirectional `&mut [f32]` / `alloc<f32>(n) in r` -> `&[f32]` coercion (`&[f32]` -> `&mut [f32]` rejected!)
        check(
            "fn step(s: &mut [f32], n: usize) { par for i in 0..n { s[i] = 1.0f32 } }\nfn sum(s: &[f32], n: usize) -> f32 { par reduce(+, 0.0f32) for i in 0..n { s[i] } }\npub fn main() -> f32 {\n  region r {\n    let n: usize = 8\n    let scores = alloc<f32>(n) in r\n    step(scores, n)\n    sum(scores, n)\n  }\n}",
        )
        .expect("&mut [f32] from alloc in region coerces to &[f32]");
        assert!(has_code(
            check("fn step(s: &mut [f32]) {}\nfn bad(ro: &[f32]) { step(ro) }"),
            "E_TYPE_MISMATCH"
        ));

        // 4. Tensor & &tensor arithmetic (`tensor + &tensor`, `&tensor @ &tensor`), while rejecting `tensor<f32> + tensor<f64>`
        check(
            "fn mlp(a: &tensor<f32>[64, 64], b: &tensor<f32>[64, 64], bias: &tensor<f32>[64, 64]) -> f32 {\n  region r {\n    let m = a @ b\n    let z = m + bias\n    z[0, 0]\n  }\n}",
        )
        .expect("tensor + &tensor and &tensor @ &tensor must pass");
        assert!(has_code(
            check(
                "fn bad(a: &tensor<f32>[4, 4], b: &tensor<f64>[4, 4]) -> tensor<f32>[4, 4] {\n  region r { a + b }\n}",
            ),
            "E_TYPE_MISMATCH"
        ));

        // 5. Final `unsafe { ... }` tail expression yields its body's value (`unsafe { ...; }` remains Unit -> E_TYPE_MISMATCH)
        check("pub fn unsafe_tail_helper(x: f64) -> f64 {\n  unsafe {\n    x * x * x\n  }\n}")
            .expect("trailing unsafe block with tail expression returns value");
        assert!(has_code(
            check("pub fn bad_unsafe_unit(x: f64) -> f64 {\n  unsafe {\n    x * x * x;\n  }\n}"),
            "E_TYPE_MISMATCH"
        ));

        // 6. HIR-ARITY: Reject wrong arity on function, closure, and builtin calls
        assert!(has_code(
            check("fn add2(a: i64, b: i64) -> i64 { a + b }\nfn bad() -> i64 { add2(1) }"),
            "E_ARG_COUNT"
        ));
        assert!(has_code(
            check("fn add2(a: i64, b: i64) -> i64 { a + b }\nfn bad() -> i64 { add2(1, 2, 3) }"),
            "E_ARG_COUNT"
        ));
        assert!(has_code(
            check("fn bad() -> i64 { let f = |x, y| x + y\n f(1) }"),
            "E_ARG_COUNT"
        ));
        assert!(has_code(
            check("fn bad() -> f64 { abs(1.0, 2.0) }"),
            "E_ARG_COUNT"
        ));

        // 7. HIR-UNBOUND / P9: Reject unbound variables/paths/variants and literal `let` patterns
        assert!(has_code(
            check("fn bad() -> i64 { x + 1 }"),
            "E_UNBOUND_VAR"
        ));
        assert!(has_code(
            check("fn bad(a: &[i64]) -> i64 { let 42 = a[0]\n x + 1 }"),
            "E_UNBOUND_VAR"
        ));
        assert!(has_code(
            check("fn bad(a: &[i64]) -> i64 { let 42 = a[0]\n 1 }"),
            "E_TYPE_MISMATCH"
        ));
        assert!(has_code(
            check("fn bad() -> i64 { missing_fn(1) }"),
            "E_UNBOUND_VAR"
        ));
        assert!(has_code(
            check("enum Tag { A, B }\nfn bad() -> Tag { Tag::Missing }"),
            "E_UNBOUND_VAR"
        ));
    }

    #[test]
    fn test_r8_unknown_struct_field_diagnostic() {
        // 1. Direct struct field read
        assert!(has_code(
            check("copy struct Point { x: f64, y: f64 }\nfn bad(p: Point) -> f64 { p.z }"),
            "E_UNKNOWN_FIELD"
        ));
        // 2. Shared & mutable reference struct field read
        assert!(has_code(
            check("copy struct Point { x: f64, y: f64 }\nfn bad(p: &Point) -> f64 { p.missing }"),
            "E_UNKNOWN_FIELD"
        ));
        assert!(has_code(
            check("copy struct Point { x: f64, y: f64 }\nfn bad(p: &mut Point) -> f64 { p.missing }"),
            "E_UNKNOWN_FIELD"
        ));
        // 3. Struct field assignment LHS
        assert!(has_code(
            check("copy struct Point { x: f64, y: f64 }\nfn bad(mut p: Point) { p.z = 1.0 }"),
            "E_UNKNOWN_FIELD"
        ));
        assert!(has_code(
            check("copy struct Point { x: f64, y: f64 }\nfn bad(p: &mut Point) { p.z = 1.0 }"),
            "E_UNKNOWN_FIELD"
        ));
        // 4. Borrowing nonexistent struct field (check_place_expr)
        assert!(has_code(
            check("copy struct Point { x: f64, y: f64 }\nfn bad(p: Point) { let _r = &p.z }"),
            "E_UNKNOWN_FIELD"
        ));
        assert!(has_code(
            check("copy struct Point { x: f64, y: f64 }\nfn bad(mut p: Point) { let _r = &mut p.z }"),
            "E_UNKNOWN_FIELD"
        ));
        // 5. Nested struct field access
        assert!(has_code(
            check("copy struct Inner { a: i64 }\ncopy struct Outer { inner: Inner }\nfn bad(o: Outer) -> i64 { o.inner.nope }"),
            "E_UNKNOWN_FIELD"
        ));
        // 6. Valid struct field accesses & writes still pass cleanly
        check("copy struct Point { x: f64, y: f64 }\nfn ok(mut p: Point, r: &Point) -> f64 { p.x = r.y\n let a = &p.x\n p.y + *a }")
            .expect("valid struct field reads, writes, and borrows must pass");
    }

    #[test]
    fn test_r8_unknown_struct_field_nested_ref_alias_and_forward_struct() {
        // 1. Forward-declared type alias to struct
        assert!(has_code(
            check("type Pt = Point\ncopy struct Point { x: f64, y: f64 }\nfn bad(p: Pt) -> f64 { p.nope }"),
            "E_UNKNOWN_FIELD"
        ));
        // 2. Forward-declared nested struct field (`Named("Inner")` in `Outer.inner`)
        assert!(has_code(
            check("struct Outer { inner: Inner }\ncopy struct Inner { a: i64 }\nfn bad(o: Outer) -> i64 { o.inner.nope }"),
            "E_UNKNOWN_FIELD"
        ));
        // 3. Arbitrarily nested references (`& &Point`, `& &mut Point`)
        assert!(has_code(
            check("copy struct Point { x: f64, y: f64 }\nfn bad(p: & &Point) -> f64 { p.nope }"),
            "E_UNKNOWN_FIELD"
        ));
        assert!(has_code(
            check("copy struct Point { x: f64, y: f64 }\nfn bad(p: & &mut Point) -> f64 { p.nope }"),
            "E_UNKNOWN_FIELD"
        ));
        assert!(has_code(
            check("copy struct Point { x: f64, y: f64 }\nfn bad(p: &mut &mut Point) { p.nope = 1.0 }"),
            "E_UNKNOWN_FIELD"
        ));
        assert!(has_code(
            check("copy struct Point { x: f64, y: f64 }\nfn bad(p: & &Point) { let _r = &p.nope }"),
            "E_UNKNOWN_FIELD"
        ));
        // 4. Valid accesses through forward alias, forward struct, and nested ref still pass
        check("type Pt = Point\nstruct Outer { inner: Inner }\ncopy struct Inner { a: i64 }\ncopy struct Point { x: f64, y: f64 }\nfn ok(p: Pt, o: Outer, r: & &Point) -> f64 { let _k: i64 = o.inner.a\n p.x + r.y }")
            .expect("valid forward alias, forward struct, and nested ref field accesses must pass");
    }

    #[test]
    fn test_v2_range_mismatched_integer_widths() {
        // Mismatched integer widths / signedness must be rejected
        assert!(has_code(
            check("fn bad() { for _i in 0i8..100i32 {} }"),
            "E_TYPE_MISMATCH"
        ));
        assert!(has_code(
            check("fn bad() { for _i in 0i8..=100i32 {} }"),
            "E_TYPE_MISMATCH"
        ));
        assert!(has_code(
            check("fn bad() { for _i in 0u8..100u32 {} }"),
            "E_TYPE_MISMATCH"
        ));
        assert!(has_code(
            check("fn bad() { for _i in 0i8..100u8 {} }"),
            "E_TYPE_MISMATCH"
        ));
        assert!(has_code(
            check("fn bad(a: i16, b: i64) { for _i in a..b {} }"),
            "E_TYPE_MISMATCH"
        ));
        // Out-of-range unsuffixed literal against narrow typed endpoint (positive & negative)
        assert!(has_code(
            check("fn bad() { for _i in 0i8..200 {} }"),
            "E_TYPE_MISMATCH"
        ));
        assert!(has_code(
            check("fn bad() { for _i in -129..10i8 {} }"),
            "E_TYPE_MISMATCH"
        ));
        assert!(has_code(
            check("fn bad() { for _i in -1..10u8 {} }"),
            "E_TYPE_MISMATCH"
        ));
        assert!(has_code(
            check("fn bad(a: Small, b: Big) { for _i in a..b {} }\ntype Small = i8\ntype Big = i32\n"),
            "E_TYPE_MISMATCH"
        ));
        // Non-integer endpoints
        assert!(has_code(
            check("fn bad() { for _i in 0.0..10.0 {} }"),
            "E_TYPE_MISMATCH"
        ));
        // Valid ranges (matching widths, unsuffixed adapting to typed endpoint, slice.len, narrow signed) must pass
        check("fn ok(a: &[f64]) { for _i in 0..a.len {} for _j in 0i8..100i8 {} for _k in 0i8..=50i8 {} for _m in 0..100i8 {} for _n in 0i8..100 {} for _q in -128..127i8 {} for _p in 0..10 {} }")
            .expect("valid integer ranges must pass");
    }

    #[test]
    fn test_v2_unknown_method_call_and_callable_struct_fields() {
        // Unknown methods on scalars, structs, slices, tensors, mps, qreg must emit E_UNKNOWN_METHOD
        assert!(has_code(
            check("fn bad(x: i64) { x.unknown_method() }"),
            "E_UNKNOWN_METHOD"
        ));
        assert!(has_code(
            check("copy struct Point { x: f64 }\nfn bad(p: Point) { p.unknown_method() }"),
            "E_UNKNOWN_METHOD"
        ));
        assert!(has_code(
            check("fn bad(s: &[f64]) { s.unknown_method() }"),
            "E_UNKNOWN_METHOD"
        ));
        assert!(has_code(
            check("fn bad() { region r { let t = tensor<f64>[4](0.0)\n t.unknown_method() } }"),
            "E_UNKNOWN_METHOD"
        ));
        assert!(has_code(
            check("fn bad() { let m = mps<f64>[4usize; 4usize]()\n m.unknown_method() }"),
            "E_UNKNOWN_METHOD"
        ));
        assert!(has_code(
            check("fn bad() { let mut q = qreg<2>()\n q.unknown_method()\n let _ = measure_all(q) }"),
            "E_UNKNOWN_METHOD"
        ));
        // Non-callable struct field called as method must emit E_NOT_CALLABLE
        assert!(has_code(
            check("copy struct Point { x: f64 }\nfn bad(p: Point) { p.x() }"),
            "E_NOT_CALLABLE"
        ));
        // Callable struct field wrong arity must emit E_ARG_COUNT
        assert!(has_code(
            check("struct Handler { cb: fn(i64) -> i64 }\nfn bad(h: Handler) -> i64 { h.cb() }"),
            "E_ARG_COUNT"
        ));
        // Unknown methods on enums, forward type aliases, and double-ref structs
        assert!(has_code(
            check("copy enum Color { Red, Blue }\nfn bad(c: Color) { c.bogus() }"),
            "E_UNKNOWN_METHOD"
        ));
        assert!(has_code(
            check("fn bad(x: MyInt) { x.bogus() }\ntype MyInt = i32\n"),
            "E_UNKNOWN_METHOD"
        ));
        assert!(has_code(
            check("copy struct Point { x: f64 }\nfn bad(p: & &Point) { p.bogus() }"),
            "E_UNKNOWN_METHOD"
        ));
        // Borrow aliasing on callable struct field args must emit E_BORROW_ALIAS
        assert!(has_code(
            check("struct PairOp { cb: fn(&mut i64, &mut i64) }\nfn bad(op: PairOp) { let mut v: i64 = 0\n op.cb(&mut v, &mut v) }"),
            "E_BORROW_ALIAS"
        ));
        // Valid built-in methods + callable struct fields (value and ref) must pass
        check(r#"
struct Handler { cb: fn(i64) -> i64 }
fn ok(h: Handler, hr: &Handler, s: &[f64]) -> i64 {
  let _l1 = s.len()
  region r {
    let mut t = tensor<f64>[4](0.0)
    let _f = t.as_flat()
    let _fm = t.as_flat_mut()
    let _rt = t.reshape([2usize, 2usize])
    let _tl = t.len()
  }
  let m = mps<f64>[4usize; 4usize]()
  let _e = m.truncation_error()
  let _chi = m.max_bond_dim()
  let _n = m.n_qubits()
  let _pb = m.peak_bytes()
  let _n2 = m.norm2()
  let _zz = m.exp_zz(0usize, 1usize)
  let _be = m.bond_entropy(0usize)
  let mut q = qreg<2>()
  let _ql = q.len()
  let _ = measure_all(q)
  h.cb(10) + hr.cb(20)
}
"#)
            .expect("valid builtin methods and callable struct fields must pass");
    }

    #[test]
    fn test_deep_else_if_chain_iterative_no_stack_overflow() {
        // 1,000 chained `else if` branches must check without stack overflow even in debug builds.
        let mut src = String::from("fn dispatch(x: usize) -> i64 {\n  if x == 0usize { 0i64 }\n");
        for i in 1usize..1000usize {
            src.push_str(&format!("  else if x == {i}usize {{ {i}i64 }}\n"));
        }
        src.push_str("  else { -1i64 }\n}\n");
        check(&src).expect("1000-branch else-if chain must pass without stack overflow");

        // Type mismatch at the tail of a deep chain must still be caught cleanly.
        let mut bad = String::from("fn dispatch_bad(x: usize) -> i64 {\n  if x == 0usize { 0i64 }\n");
        for i in 1usize..300usize {
            bad.push_str(&format!("  else if x == {i}usize {{ {i}i64 }}\n"));
        }
        bad.push_str("  else { true }\n}\n");
        assert!(has_code(check(&bad), "E_TYPE_MISMATCH"));

        // Linear move consistency across chained branches must still be enforced.
        let lin_bad = r#"
lin struct Tok { id: i64 }
fn consume(t: Tok) -> i64 { t.id }
fn bad_lin(x: i64, t: Tok) -> i64 {
  if x == 0i64 {
    consume(t)
  } else if x == 1i64 {
    consume(t)
  } else {
    42i64
  }
}
"#;
        assert!(has_code(check(lin_bad), "E_LIN_BRANCH_MISMATCH"));
    }

    #[test]
    fn test_reject_unrecognized_attributes() {
        for bad in [
            "#reversible\nfn f() {}",
            "#nonexistent_attr\nstruct S { x: i32 }",
            "struct S { #unknown_field_attr x: i32 }",
            "fn f() { #bogus let x = 1 }",
            "fn f() { #bogus for i in 0..1 {} }",
            "fn f() { #bogus par for i in 0..1 {} }",
            "fn f() { #bogus par {} }",
            "fn f() -> i32 { #bogus par { 1i32 } }",
        ] {
            assert!(
                has_code(check(bad), "E_INVALID_ATTR"),
                "expected E_INVALID_ATTR for:\n{bad}"
            );
        }
        // Known attributes must continue to pass cleanly
        let ok = r#"
#repr(C)
#packed
struct Pkt {
  #offset(0) a: u32,
  #offset(4) b: u32,
}
#simd
#fast_math
#pure
#orig_sym("foo")
#orig_addr(0x1000)
fn kernel(xs: &mut [f32], n: usize) {
  #tile(4)
  #unroll(2)
  for i in 0usize..n {
    xs[i] = xs[i] + 1.0f32
  }
}
"#;
        check(ok).expect("known attributes must pass HIR validation");
    }

    #[test]
    fn test_v28_contextually_typed_i64_literal_overflow_and_valid_bounds() {
        // 1. Unsuffixed integer literals > i64::MAX contextually typed as `i64` (or `isize` / default)
        //    MUST be rejected with [E_INT_LITERAL_OVERFLOW] instead of silently wrapping negative!
        for bad in [
            "fn f() { let _x: i64 = 9223372036854775808 }",
            "fn f() { let _x: i64 = 18446744073709551615 }",
            "fn f() { let _x: i64 = 0x8000000000000000 }",
            "fn f() { let _x: i64 = 0xffffffffffffffff }",
            "fn f() { let _x: isize = 9223372036854775808 }",
            "fn f() { let _x = 9223372036854775808 }",
            "fn f() { let _x: i64 = -9223372036854775809 }",
            "const C: i64 = 9223372036854775808;",
            "const C: i64 = 18446744073709551615;",
            "fn f() -> i64 { 9223372036854775808 }",
            "fn f() -> i64 { return 18446744073709551615 }",
            "fn f() { let mut x: i64 = 0\n x = 9223372036854775808 }",
            "fn f() { let mut x: i64 = 0\n x += 9223372036854775808 }",
            "fn takes_i64(_v: i64) {}\nfn f() { takes_i64(9223372036854775808) }",
            "copy struct BoxI64 { v: i64 }\nfn f() { let _b = BoxI64(9223372036854775808) }",
            "copy struct BoxI64 { v: i64 }\nfn f(mut b: BoxI64) { b.v = 9223372036854775808 }",
            "copy enum OptI64 { Some(i64), None }\nfn f() { let _o = OptI64::Some(9223372036854775808) }",
            "fn f(a: &mut [i64]) { a[0] = 9223372036854775808 }",
            "fn f(x: i64) -> i64 { x + 9223372036854775808 }",
            "fn f(x: i64) -> bool { x == 9223372036854775808 }",
            "fn f(c: bool) -> i64 { if c { 1 } else { 9223372036854775808 } }",
            "fn f(x: i64) -> i64 { match x { 9223372036854775808 => 1, _ => 0 } }",
            "fn f() { let _a: [i64; 2] = [1, 9223372036854775808] }",
            "fn f() { let _t: (i64, u64) = (9223372036854775808, 18446744073709551615) }",
            "type MyI64 = i64\nfn f() { let _x: MyI64 = 9223372036854775808 }",
            "fn f() { print_i64(9223372036854775808) }",
            "fn f() { let _x: i64 = 1 + 9223372036854775808 }",
            "fn f() { let _x: u64 = -1 }",
            "fn f() { for _i in 0..9223372036854775808 {} }",
            "fn f() { let _c: fn() -> i64 = || 9223372036854775808 }",
            "fn f() { let _c = || 9223372036854775808 }",
            "fn f() -> bool { 9223372036854775808 > 0 }",
            "fn f() -> bool { 1 < 9223372036854775808 }",
            "fn f(x: i64) -> bool { x == (1 + 9223372036854775808) }",
            "fn f() -> bool { (1 + 9223372036854775808) > 0 }",
            "fn f() -> i64 { 1 << 9223372036854775808 }",
            "fn f() -> f64 { 9223372036854775808 as f64 }",
            "fn f() -> i64 { 9223372036854775808 as i64 }",
            "fn f() { 9223372036854775808; }",
            "fn f() -> i64 { match 9223372036854775808 { _ => 0 } }",
            "fn f() { assert(9223372036854775808 > 0) }",
            "fn f() { while 9223372036854775808 < 0 { break } }",
        ] {
            assert!(
                has_code(check(bad), "E_INT_LITERAL_OVERFLOW"),
                "expected E_INT_LITERAL_OVERFLOW for:\n{bad}"
            );
        }

        // 2. Valid unsuffixed & suffixed boundary literals (i64::MIN..=i64::MAX, u64/usize up to u64::MAX)
        //    MUST pass cleanly!
        let ok = r#"
type MyI64 = i64
type MyU64 = u64
const C_I64_MAX: i64 = 9223372036854775807
const C_I64_MIN: i64 = -9223372036854775808
const C_U64_MAX: u64 = 18446744073709551615
const C_HEX_U64: u64 = 0xffffffffffffffff

copy struct Pair64 { s: i64, u: u64 }
copy enum Val64 { Signed(i64), Unsigned(u64) }

fn takes_both(s: i64, u: u64) -> u64 {
  let _ = s
  u
}

fn ret_u64() -> u64 { 18446744073709551615 }
fn ret_i64_max() -> i64 { 9223372036854775807 }
fn ret_i64_min() -> i64 { -9223372036854775808 }

fn ok_all(c: bool, mut u_in: u64) -> u64 {
  let a: i64 = 9223372036854775807
  let b: i64 = -9223372036854775808
  let a2: MyI64 = 9223372036854775807i64
  let u1: u64 = 18446744073709551615
  let u2: usize = 0xffffffffffffffff
  let u3: MyU64 = 18446744073709551615u64
  let u4: u64 = if c { 0 } else { 18446744073709551615 }
  let u5: u64 = 1 + 18446744073709551614
  let p = Pair64(9223372036854775807, 18446744073709551615)
  let _v1 = Val64::Signed(-9223372036854775808)
  let _v2 = Val64::Unsigned(18446744073709551615)
  let _t: (i64, u64) = (9223372036854775807, 18446744073709551615)
  let _arr: [u64; 2] = [0, 18446744073709551615]
  let _wrap: i64 = 18446744073709551615u64 as i64
  let _cast_u1: u64 = 9223372036854775808 as u64
  let _cast_u2: u64 = -1 as u64
  let _u_div: u64 = 18446744073709551615 / 3
  let _u_shr: u64 = 18446744073709551615 >> 1
  u_in = 18446744073709551615
  let _m = match u_in { 18446744073709551615 => 1u64, _ => 0u64 }
  let _ = (a, b, a2, u1, u2, u3, u4, u5, p, _cast_u1, _cast_u2, _u_div, _u_shr, C_I64_MAX, C_I64_MIN, C_U64_MAX, C_HEX_U64)
  takes_both(9223372036854775807, 18446744073709551615) + ret_u64() + (ret_i64_max() as u64) + (ret_i64_min() as u64)
}
"#;
        check(ok).expect("valid contextual i64/u64 boundary literals must pass");
    }
}
