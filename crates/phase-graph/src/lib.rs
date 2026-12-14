use std::collections::HashMap;

use phase_ast::*;
use phase_hir::{effect, linearity, OverlayEdgeKind, TypedHir};
use phase_lexer::Span;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum GraphError {
    #[error("JSON serialization/deserialization error: {0}")]
    Json(String),
    #[error("binary format error: {0}")]
    BinaryFormat(String),
    #[error("CRC-32C checksum mismatch: expected 0x{expected:08x}, got 0x{actual:08x}")]
    CrcMismatch { expected: u32, actual: u32 },
    #[error("invalid graph reconstruction: {0}")]
    InvalidGraph(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum TypeKind {
    Unit = 0,
    Bool = 1,
    Int = 2,
    UInt = 3,
    Float = 4,
    Str = 5,
    Char = 6,
    Named = 7,
    Struct = 8,
    Enum = 9,
    Alias = 10,
    Ref = 11,
    MutRef = 12,
    Slice = 13,
    MutSlice = 14,
    Ptr = 15,
    MutPtr = 16,
    Array = 17,
    Tuple = 18,
    Fn = 19,
    Tensor = 20,
    Mps = 21,
    QBit = 22,
    QReg = 23,
    Infer = 24,
    SoaTable = 25,
    Bit1 = 26,
    Trit2 = 27,
}

impl TypeKind {
    fn from_u8(v: u8) -> Result<Self, GraphError> {
        match v {
            0 => Ok(Self::Unit),
            1 => Ok(Self::Bool),
            2 => Ok(Self::Int),
            3 => Ok(Self::UInt),
            4 => Ok(Self::Float),
            5 => Ok(Self::Str),
            6 => Ok(Self::Char),
            7 => Ok(Self::Named),
            8 => Ok(Self::Struct),
            9 => Ok(Self::Enum),
            10 => Ok(Self::Alias),
            11 => Ok(Self::Ref),
            12 => Ok(Self::MutRef),
            13 => Ok(Self::Slice),
            14 => Ok(Self::MutSlice),
            15 => Ok(Self::Ptr),
            16 => Ok(Self::MutPtr),
            17 => Ok(Self::Array),
            18 => Ok(Self::Tuple),
            19 => Ok(Self::Fn),
            20 => Ok(Self::Tensor),
            21 => Ok(Self::Mps),
            22 => Ok(Self::QBit),
            23 => Ok(Self::QReg),
            24 => Ok(Self::Infer),
            25 => Ok(Self::SoaTable),
            26 => Ok(Self::Bit1),
            27 => Ok(Self::Trit2),
            _ => Err(GraphError::BinaryFormat(format!("invalid TypeKind {v}"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum NodeKind {
    Program = 0,
    Mod = 1,
    Use = 2,
    Const = 3,
    TypeAlias = 4,
    TypeParam = 5,
    TypeRef = 6,
    StructDecl = 7,
    EnumDecl = 8,
    FieldDecl = 9,
    VariantDecl = 10,
    ExternDecl = 11,
    ExternFn = 12,
    FnDecl = 13,
    QKernelDecl = 14,
    Param = 15,
    Binding = 16,
    ContractRequires = 17,
    ContractEnsures = 18,
    Block = 19,
    Let = 20,
    Assign = 21,
    Return = 22,
    Break = 23,
    Continue = 24,
    Invariant = 25,
    Assert = 26,
    Region = 27,
    ParBlock = 28,
    ParFor = 29,
    ParReduce = 30,
    For = 31,
    While = 32,
    UnsafeBlock = 33,
    Literal = 34,
    PathRef = 35,
    TupleLit = 36,
    ArrayLit = 37,
    Alloc = 38,
    QRegNew = 39,
    TensorNew = 40,
    MpsNew = 41,
    TensorContract = 42,
    ContractTerm = 43,
    UnaryOp = 44,
    BinaryOp = 45,
    Range = 46,
    Cast = 47,
    FieldAccess = 48,
    Index = 49,
    Call = 50,
    NamedArg = 51,
    If = 52,
    Match = 53,
    MatchArm = 54,
    Closure = 55,
    Pattern = 56,
    Attr = 57,
    SoaTableDecl = 58,
}

impl NodeKind {
    fn from_u8(v: u8) -> Result<Self, GraphError> {
        match v {
            0 => Ok(Self::Program),
            1 => Ok(Self::Mod),
            2 => Ok(Self::Use),
            3 => Ok(Self::Const),
            4 => Ok(Self::TypeAlias),
            5 => Ok(Self::TypeParam),
            6 => Ok(Self::TypeRef),
            7 => Ok(Self::StructDecl),
            8 => Ok(Self::EnumDecl),
            9 => Ok(Self::FieldDecl),
            10 => Ok(Self::VariantDecl),
            11 => Ok(Self::ExternDecl),
            12 => Ok(Self::ExternFn),
            13 => Ok(Self::FnDecl),
            14 => Ok(Self::QKernelDecl),
            15 => Ok(Self::Param),
            16 => Ok(Self::Binding),
            17 => Ok(Self::ContractRequires),
            18 => Ok(Self::ContractEnsures),
            19 => Ok(Self::Block),
            20 => Ok(Self::Let),
            21 => Ok(Self::Assign),
            22 => Ok(Self::Return),
            23 => Ok(Self::Break),
            24 => Ok(Self::Continue),
            25 => Ok(Self::Invariant),
            26 => Ok(Self::Assert),
            27 => Ok(Self::Region),
            28 => Ok(Self::ParBlock),
            29 => Ok(Self::ParFor),
            30 => Ok(Self::ParReduce),
            31 => Ok(Self::For),
            32 => Ok(Self::While),
            33 => Ok(Self::UnsafeBlock),
            34 => Ok(Self::Literal),
            35 => Ok(Self::PathRef),
            36 => Ok(Self::TupleLit),
            37 => Ok(Self::ArrayLit),
            38 => Ok(Self::Alloc),
            39 => Ok(Self::QRegNew),
            40 => Ok(Self::TensorNew),
            41 => Ok(Self::MpsNew),
            42 => Ok(Self::TensorContract),
            43 => Ok(Self::ContractTerm),
            44 => Ok(Self::UnaryOp),
            45 => Ok(Self::BinaryOp),
            46 => Ok(Self::Range),
            47 => Ok(Self::Cast),
            48 => Ok(Self::FieldAccess),
            49 => Ok(Self::Index),
            50 => Ok(Self::Call),
            51 => Ok(Self::NamedArg),
            52 => Ok(Self::If),
            53 => Ok(Self::Match),
            54 => Ok(Self::MatchArm),
            55 => Ok(Self::Closure),
            56 => Ok(Self::Pattern),
            57 => Ok(Self::Attr),
            58 => Ok(Self::SoaTableDecl),
            _ => Err(GraphError::BinaryFormat(format!("invalid NodeKind {v}"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum EdgeKind {
    AstChild = 0,
    Data = 1,
    Control = 2,
    Region = 3,
    Borrow = 4,
    LinearConsume = 5,
    TensorContract = 6,
    ContractObligation = 7,
}

impl EdgeKind {
    fn from_u8(v: u8) -> Result<Self, GraphError> {
        match v {
            0 => Ok(Self::AstChild),
            1 => Ok(Self::Data),
            2 => Ok(Self::Control),
            3 => Ok(Self::Region),
            4 => Ok(Self::Borrow),
            5 => Ok(Self::LinearConsume),
            6 => Ok(Self::TensorContract),
            7 => Ok(Self::ContractObligation),
            _ => Err(GraphError::BinaryFormat(format!("invalid EdgeKind {v}"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum EdgeSlot {
    Item = 0,
    Attr = 1,
    Arg = 2,
    TypeParam = 3,
    TypeRef = 4,
    Field = 5,
    Variant = 6,
    Payload = 7,
    Param = 8,
    RetType = 9,
    Requires = 10,
    Ensures = 11,
    Stmt = 12,
    Tail = 13,
    Pattern = 14,
    Init = 15,
    Lhs = 16,
    Rhs = 17,
    Value = 18,
    Cond = 19,
    IterVar = 20,
    IterRange = 21,
    Body = 22,
    ThenBranch = 23,
    ElseBranch = 24,
    Scrutinee = 25,
    Arm = 26,
    Term = 27,
    Dim = 28,
    Target = 29,
    Index = 30,
    Elem = 31,
}

impl EdgeSlot {
    fn from_u8(v: u8) -> Result<Self, GraphError> {
        match v {
            0 => Ok(Self::Item),
            1 => Ok(Self::Attr),
            2 => Ok(Self::Arg),
            3 => Ok(Self::TypeParam),
            4 => Ok(Self::TypeRef),
            5 => Ok(Self::Field),
            6 => Ok(Self::Variant),
            7 => Ok(Self::Payload),
            8 => Ok(Self::Param),
            9 => Ok(Self::RetType),
            10 => Ok(Self::Requires),
            11 => Ok(Self::Ensures),
            12 => Ok(Self::Stmt),
            13 => Ok(Self::Tail),
            14 => Ok(Self::Pattern),
            15 => Ok(Self::Init),
            16 => Ok(Self::Lhs),
            17 => Ok(Self::Rhs),
            18 => Ok(Self::Value),
            19 => Ok(Self::Cond),
            20 => Ok(Self::IterVar),
            21 => Ok(Self::IterRange),
            22 => Ok(Self::Body),
            23 => Ok(Self::ThenBranch),
            24 => Ok(Self::ElseBranch),
            25 => Ok(Self::Scrutinee),
            26 => Ok(Self::Arm),
            27 => Ok(Self::Term),
            28 => Ok(Self::Dim),
            29 => Ok(Self::Target),
            30 => Ok(Self::Index),
            31 => Ok(Self::Elem),
            _ => Err(GraphError::BinaryFormat(format!("invalid EdgeSlot {v}"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IrMode {
    Copy = 0,
    Aff = 1,
    Lin = 2,
}

impl IrMode {
    fn from_u8(v: u8) -> Result<Self, GraphError> {
        match v {
            0 => Ok(Self::Copy),
            1 => Ok(Self::Aff),
            2 => Ok(Self::Lin),
            _ => Err(GraphError::BinaryFormat(format!("invalid IrMode {v}"))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphSpan {
    pub id: u32,
    pub file_str: u32,
    pub start_byte: u32,
    pub end_byte: u32,
    pub line: u32,
    pub col: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphRegion {
    pub id: u32,
    pub name_str: u32,
    pub parent_region: Option<u32>,
    pub span_id: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphType {
    pub id: u32,
    pub mode: IrMode,
    pub kind: TypeKind,
    pub region_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name_str: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bit_width: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elem_type: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub param_types: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dim_nodes: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphNode {
    pub id: u32,
    pub kind: NodeKind,
    pub type_id: u32,
    pub region_id: u32,
    pub linearity_mask: u8,
    pub effect_mask: u16,
    pub span_id: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub op_or_name_str: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aux_str: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub imm_i64: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub imm_u64: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub imm_f64: Option<f64>,
    pub flags: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphEdge {
    pub src: u32,
    pub dst: u32,
    pub kind: EdgeKind,
    pub slot: EdgeSlot,
    pub order: u16,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphIr {
    pub version: u32,
    pub module: String,
    pub strings: Vec<String>,
    pub spans: Vec<GraphSpan>,
    pub regions: Vec<GraphRegion>,
    pub types: Vec<GraphType>,
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<GraphEdge>,
    pub roots: Vec<u32>,
}

pub fn ast_to_graph(prog: &Program) -> GraphIr {
    ast_to_graph_with_hir(prog, None, "main")
}

pub fn ast_to_graph_with_hir(prog: &Program, hir: Option<&TypedHir>, module: &str) -> GraphIr {
    let mut b = GraphBuilder::new(hir, module);
    b.build(prog)
}

pub fn encode_json(ir: &GraphIr) -> Result<String, GraphError> {
    serde_json::to_string_pretty(ir).map_err(|e| GraphError::Json(e.to_string()))
}

pub fn decode_json(json: &str) -> Result<GraphIr, GraphError> {
    serde_json::from_str(json).map_err(|e| GraphError::Json(e.to_string()))
}

struct GraphBuilder<'a> {
    hir: Option<&'a TypedHir>,
    module: String,
    strings: Vec<String>,
    string_map: HashMap<String, u32>,
    spans: Vec<GraphSpan>,
    span_map: HashMap<(u32, u32, u32, u32, u32), u32>,
    regions: Vec<GraphRegion>,
    region_names: HashMap<String, u32>,
    types: Vec<GraphType>,
    nodes: Vec<GraphNode>,
    edges: Vec<GraphEdge>,
    ast_to_graph_id: HashMap<NodeId, u32>,
    cur_region: u32,
}

impl<'a> GraphBuilder<'a> {
    fn new(hir: Option<&'a TypedHir>, module: &str) -> Self {
        let mut b = Self {
            hir,
            module: module.to_string(),
            strings: Vec::new(),
            string_map: HashMap::new(),
            spans: Vec::new(),
            span_map: HashMap::new(),
            regions: Vec::new(),
            region_names: HashMap::new(),
            types: Vec::new(),
            nodes: Vec::new(),
            edges: Vec::new(),
            ast_to_graph_id: HashMap::new(),
            cur_region: 0,
        };
        let root_name = b.intern_str("__global");
        b.intern_str(module);
        let root_span = b.intern_span(Span::new(0, 0, 0, 1, 1));
        b.regions.push(GraphRegion {
            id: 0,
            name_str: root_name,
            parent_region: None,
            span_id: root_span,
        });
        b.region_names.insert("__global".to_string(), 0);
        // Reserve Type 0 = Infer, Type 1 = Unit
        b.types.push(GraphType {
            id: 0,
            mode: IrMode::Copy,
            kind: TypeKind::Infer,
            region_id: None,
            name_str: None,
            bit_width: None,
            elem_type: None,
            param_types: Vec::new(),
            dim_nodes: Vec::new(),
        });
        b.types.push(GraphType {
            id: 1,
            mode: IrMode::Copy,
            kind: TypeKind::Unit,
            region_id: None,
            name_str: None,
            bit_width: None,
            elem_type: None,
            param_types: Vec::new(),
            dim_nodes: Vec::new(),
        });
        b
    }

    fn intern_str(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.string_map.get(s) {
            return id;
        }
        let id = self.strings.len() as u32;
        self.strings.push(s.to_string());
        self.string_map.insert(s.to_string(), id);
        id
    }

    fn intern_span(&mut self, sp: Span) -> u32 {
        let line = sp.line.max(1);
        let col = sp.col.max(1);
        let key = (sp.file_id, sp.start, sp.end, line, col);
        if let Some(&id) = self.span_map.get(&key) {
            return id;
        }
        let file_s = format!("file_{}", sp.file_id);
        let file_str = self.intern_str(&file_s);
        let id = self.spans.len() as u32;
        self.spans.push(GraphSpan {
            id,
            file_str,
            start_byte: sp.start,
            end_byte: sp.end,
            line,
            col,
        });
        self.span_map.insert(key, id);
        id
    }

    fn ensure_region(&mut self, name: &str, span: Span, parent: Option<u32>) -> u32 {
        if let Some(&id) = self.region_names.get(name) {
            return id;
        }
        let id = self.regions.len() as u32;
        let name_str = self.intern_str(name);
        let span_id = self.intern_span(span);
        self.regions.push(GraphRegion {
            id,
            name_str,
            parent_region: parent,
            span_id,
        });
        self.region_names.insert(name.to_string(), id);
        id
    }

    fn alloc_node(
        &mut self,
        ast_id: Option<NodeId>,
        kind: NodeKind,
        span: Span,
        op_or_name: Option<&str>,
        aux: Option<&str>,
        flags: u32,
    ) -> u32 {
        let id = self.nodes.len() as u32;
        let span_id = self.intern_span(span);
        let op_or_name_str = op_or_name.map(|s| self.intern_str(s));
        let aux_str = aux.map(|s| self.intern_str(s));

        let (linearity_mask, effect_mask, type_id) = if let (Some(aid), Some(h)) = (ast_id, self.hir) {
            let lm = h.node_linearity.get(&aid).copied().unwrap_or(linearity::IS_COPY);
            let em = h.node_effects.get(&aid).copied().unwrap_or(effect::PURE);
            let tid = if let Some(ht) = h.node_types.get(&aid) {
                self.intern_hir_type(ht)
            } else {
                0
            };
            (lm, em, tid)
        } else {
            (linearity::IS_COPY, effect::PURE, 0)
        };

        if let Some(aid) = ast_id {
            self.ast_to_graph_id.insert(aid, id);
        }

        self.nodes.push(GraphNode {
            id,
            kind,
            type_id,
            region_id: self.cur_region,
            linearity_mask,
            effect_mask,
            span_id,
            op_or_name_str,
            aux_str,
            imm_i64: None,
            imm_u64: None,
            imm_f64: None,
            flags,
        });
        id
    }

    fn intern_hir_type(&mut self, _ht: &phase_hir::HirType) -> u32 {
        // Basic HIR type summary tag for node.type_id
        let mode = match _ht.mode() {
            Mode::Copy => IrMode::Copy,
            Mode::Aff => IrMode::Aff,
            Mode::Lin => IrMode::Lin,
        };
        let (kind, bw, name) = match _ht {
            phase_hir::HirType::Unit => return 1,
            phase_hir::HirType::Bool => (TypeKind::Bool, Some(1), Some("bool")),
            phase_hir::HirType::Int(w) => (TypeKind::Int, Some(*w), None),
            phase_hir::HirType::UInt(w) => (TypeKind::UInt, Some(*w), None),
            phase_hir::HirType::Float(w) => (TypeKind::Float, Some(*w), None),
            phase_hir::HirType::Bit1 => (TypeKind::Bit1, Some(1), Some("b1")),
            phase_hir::HirType::Trit2 => (TypeKind::Trit2, Some(2), Some("t2")),
            phase_hir::HirType::Str => (TypeKind::Str, None, Some("str")),
            phase_hir::HirType::Char => (TypeKind::Char, Some(32), Some("char")),
            phase_hir::HirType::QBit => (TypeKind::QBit, None, None),
            phase_hir::HirType::QReg { .. } => (TypeKind::QReg, None, None),
            phase_hir::HirType::Tensor { .. } => (TypeKind::Tensor, None, None),
            phase_hir::HirType::Mps { .. } => (TypeKind::Mps, None, None),
            phase_hir::HirType::Ref { .. } => (TypeKind::Ref, None, None),
            phase_hir::HirType::MutRef { .. } => (TypeKind::MutRef, None, None),
            phase_hir::HirType::Slice { .. } | phase_hir::HirType::RefSlice { .. } => {
                (TypeKind::Slice, None, None)
            }
            phase_hir::HirType::Ptr { is_mut, .. } => (
                if *is_mut { TypeKind::MutPtr } else { TypeKind::Ptr },
                None,
                None,
            ),
            phase_hir::HirType::Array { .. } => (TypeKind::Array, None, None),
            phase_hir::HirType::Tuple(_) => (TypeKind::Tuple, None, None),
            phase_hir::HirType::Fn { .. } => (TypeKind::Fn, None, None),
            phase_hir::HirType::Struct { name, .. } => (TypeKind::Struct, None, Some(name.as_str())),
            phase_hir::HirType::SoaTable { name, .. } => {
                (TypeKind::SoaTable, None, Some(name.as_str()))
            }
            phase_hir::HirType::Enum { name, .. } => (TypeKind::Enum, None, Some(name.as_str())),
            phase_hir::HirType::Named(n) | phase_hir::HirType::TypeParam { name: n, .. } => {
                (TypeKind::Named, None, Some(n.as_str()))
            }
            _ => return 0,
        };
        let name_str = name.map(|n| self.intern_str(n));
        let id = self.types.len() as u32;
        self.types.push(GraphType {
            id,
            mode,
            kind,
            region_id: None,
            name_str,
            bit_width: bw,
            elem_type: None,
            param_types: Vec::new(),
            dim_nodes: Vec::new(),
        });
        id
    }

    fn add_edge(&mut self, src: u32, dst: u32, kind: EdgeKind, slot: EdgeSlot, order: u16) {
        self.edges.push(GraphEdge {
            src,
            dst,
            kind,
            slot,
            order,
        });
    }

    fn build(&mut self, prog: &Program) -> GraphIr {
        let root_id = self.alloc_node(Some(prog.id), NodeKind::Program, prog.span, None, None, 0);
        for (i, item) in prog.items.iter().enumerate() {
            let item_nid = self.emit_item(item);
            self.add_edge(root_id, item_nid, EdgeKind::AstChild, EdgeSlot::Item, i as u16);
        }

        if let Some(h) = self.hir {
            for oe in &h.overlay_edges {
                if let (Some(&src), Some(&dst)) = (
                    self.ast_to_graph_id.get(&oe.src),
                    self.ast_to_graph_id.get(&oe.dst),
                ) {
                    let kind = match oe.kind {
                        OverlayEdgeKind::Data => EdgeKind::Data,
                        OverlayEdgeKind::Control => EdgeKind::Control,
                        OverlayEdgeKind::Region => EdgeKind::Region,
                        OverlayEdgeKind::Borrow => EdgeKind::Borrow,
                        OverlayEdgeKind::LinearConsume => EdgeKind::LinearConsume,
                        OverlayEdgeKind::TensorContract => EdgeKind::TensorContract,
                        OverlayEdgeKind::ContractObligation => EdgeKind::ContractObligation,
                    };
                    self.add_edge(src, dst, kind, EdgeSlot::Value, 0);
                }
            }
        }

        self.edges
            .sort_by_key(|e| (e.src, e.order, e.kind as u8, e.slot as u8, e.dst));

        GraphIr {
            version: 1,
            module: self.module.clone(),
            strings: std::mem::take(&mut self.strings),
            spans: std::mem::take(&mut self.spans),
            regions: std::mem::take(&mut self.regions),
            types: std::mem::take(&mut self.types),
            nodes: std::mem::take(&mut self.nodes),
            edges: std::mem::take(&mut self.edges),
            roots: vec![root_id],
        }
    }

    fn mode_to_bits(m: Option<Mode>) -> u32 {
        match m {
            None => 0,
            Some(Mode::Copy) => 1,
            Some(Mode::Aff) => 2,
            Some(Mode::Lin) => 3,
        }
    }

    fn emit_attrs(&mut self, parent: u32, attrs: &[Attr]) {
        for (i, attr) in attrs.iter().enumerate() {
            let aid = self.alloc_node(Some(attr.id), NodeKind::Attr, attr.span, Some(&attr.name), None, 0);
            for (j, arg) in attr.args.iter().enumerate() {
                let arg_nid = self.emit_arg(arg);
                self.add_edge(aid, arg_nid, EdgeKind::AstChild, EdgeSlot::Arg, j as u16);
            }
            self.add_edge(parent, aid, EdgeKind::AstChild, EdgeSlot::Attr, i as u16);
        }
    }

    fn emit_arg(&mut self, arg: &Arg) -> u32 {
        if let Some(name) = &arg.name {
            let nid = self.alloc_node(Some(arg.id), NodeKind::NamedArg, arg.span, Some(name), None, 0);
            let val = self.emit_expr(&arg.value);
            self.add_edge(nid, val, EdgeKind::AstChild, EdgeSlot::Value, 0);
            nid
        } else {
            self.emit_expr(&arg.value)
        }
    }

    fn emit_type_param(&mut self, tp: &TypeParam) -> u32 {
        match &tp.kind {
            TypeParamKind::Region { name } => {
                self.alloc_node(Some(tp.id), NodeKind::TypeParam, tp.span, Some(name), None, 1)
            }
            TypeParamKind::Type { mode, name, bound } => {
                let flags = Self::mode_to_bits(*mode) << 1;
                self.alloc_node(
                    Some(tp.id),
                    NodeKind::TypeParam,
                    tp.span,
                    Some(name),
                    bound.as_deref(),
                    flags,
                )
            }
        }
    }

    fn emit_type_ref(&mut self, ty: &TypeExpr) -> u32 {
        self.emit_type_ref_inner(ty, Some(ty.id))
    }

    fn emit_synthetic_type_ref(&mut self, ty: &TypeExpr) -> u32 {
        self.emit_type_ref_inner(ty, None)
    }

    fn emit_type_ref_inner(&mut self, ty: &TypeExpr, ast_id: Option<NodeId>) -> u32 {
        let mut all_dims = Vec::new();
        let mut explicit_modes_trail = Vec::new();
        let mut spans_trail = Vec::new();
        let tid = self.build_graph_type(ty, &mut all_dims, &mut explicit_modes_trail, &mut spans_trail);

        let outer_bits = Self::mode_to_bits(ty.mode);
        let inner_mode = match &ty.base {
            BaseType::Ref { inner, .. } => match inner.as_ref() {
                RefInner::Type(t) => t.mode,
                RefInner::Slice { elem, .. } => elem.mode,
            },
            BaseType::Ptr { inner, .. } => inner.mode,
            BaseType::Array { elem, .. } => elem.mode,
            BaseType::Tensor { elem, .. } => elem.mode,
            BaseType::Mps { elem, .. } => elem.mode,
            _ => None,
        };
        let inner_bits = Self::mode_to_bits(inner_mode);
        let qreg_paren_bit = match &ty.base {
            BaseType::QReg {
                dim: ConstDim::Expr(_),
            } => 1u32 << 4,
            _ => 0,
        };
        let fn_region_bit = match &ty.base {
            BaseType::Fn {
                region: Some(_), ..
            } => 1u32 << 5,
            _ => 0,
        };
        let flags = outer_bits | (inner_bits << 2) | qreg_paren_bit | fn_region_bit;
        let has_modes = explicit_modes_trail.iter().any(|m| m.is_some());
        let outer_span_id = self.intern_span(ty.span);
        let has_extra_spans = spans_trail.len() > 1
            || spans_trail
                .first()
                .is_some_and(|&(ts, ps)| ts != outer_span_id || ps != outer_span_id);
        let aux = if has_modes || has_extra_spans {
            let m_part = explicit_modes_trail
                .iter()
                .map(|m| match m {
                    None => "0",
                    Some(Mode::Copy) => "1",
                    Some(Mode::Aff) => "2",
                    Some(Mode::Lin) => "3",
                })
                .collect::<Vec<_>>()
                .join(",");
            let s_part = spans_trail
                .iter()
                .map(|&(ts, ps)| format!("{ts}/{ps}"))
                .collect::<Vec<_>>()
                .join(",");
            Some(format!("m:{m_part};s:{s_part}"))
        } else {
            None
        };

        let nid = self.alloc_node(
            ast_id,
            NodeKind::TypeRef,
            ty.span,
            None,
            aux.as_deref(),
            flags,
        );
        self.nodes[nid as usize].type_id = tid;
        for (i, dim_nid) in all_dims.into_iter().enumerate() {
            self.add_edge(nid, dim_nid, EdgeKind::AstChild, EdgeSlot::Dim, i as u16);
        }
        nid
    }

    fn build_graph_type(
        &mut self,
        ty: &TypeExpr,
        all_dims: &mut Vec<u32>,
        modes_trail: &mut Vec<Option<Mode>>,
        spans_trail: &mut Vec<(u32, u32)>,
    ) -> u32 {
        modes_trail.push(ty.mode);
        let ty_span_id = self.intern_span(ty.span);
        let path_span_id = match &ty.base {
            BaseType::Named { path, .. } => self.intern_span(path.span),
            _ => ty_span_id,
        };
        spans_trail.push((ty_span_id, path_span_id));
        let region_id = ty
            .region
            .as_ref()
            .map(|r| self.ensure_region(r, ty.span, Some(self.cur_region)));

        let (kind, mut mode, name_str, bit_width, elem_type, param_types, dim_nodes, extra_region) =
            match &ty.base {
                BaseType::Unit => (TypeKind::Unit, IrMode::Copy, None, None, None, vec![], vec![], None),
                BaseType::QBit => (TypeKind::QBit, IrMode::Lin, None, None, None, vec![], vec![], None),
                BaseType::QReg { dim } => {
                    let dn = match dim {
                        ConstDim::Int {
                            value,
                            suffix,
                            raw,
                            span,
                        } => {
                            let id = self.alloc_node(
                                None,
                                NodeKind::Literal,
                                *span,
                                Some(raw),
                                suffix.as_deref(),
                                1,
                            );
                            self.nodes[id as usize].imm_u64 = Some(*value);
                            id
                        }
                        ConstDim::Ident { name, span } => {
                            self.alloc_node(None, NodeKind::PathRef, *span, Some(name), None, 0)
                        }
                        ConstDim::Expr(e) => self.emit_expr(e),
                    };
                    all_dims.push(dn);
                    (TypeKind::QReg, IrMode::Lin, None, None, None, vec![], vec![dn], None)
                }
                BaseType::Tensor { elem, dims } => {
                    let et = self.build_graph_type(elem, all_dims, modes_trail, spans_trail);
                    let mut dns = Vec::new();
                    for d in dims {
                        let dn = self.emit_expr(d);
                        all_dims.push(dn);
                        dns.push(dn);
                    }
                    (TypeKind::Tensor, IrMode::Aff, None, None, Some(et), vec![], dns, None)
                }
                BaseType::Mps { elem, length, chi } => {
                    let et = self.build_graph_type(elem, all_dims, modes_trail, spans_trail);
                    let l_dn = self.emit_expr(length);
                    let c_dn = self.emit_expr(chi);
                    all_dims.push(l_dn);
                    all_dims.push(c_dn);
                    (
                        TypeKind::Mps,
                        IrMode::Aff,
                        None,
                        None,
                        Some(et),
                        vec![],
                        vec![l_dn, c_dn],
                        None,
                    )
                }
                BaseType::Ref { is_mut, inner } => match inner.as_ref() {
                    RefInner::Slice { elem, len } => {
                        let et = self.build_graph_type(elem, all_dims, modes_trail, spans_trail);
                        let mut dns = Vec::new();
                        if let Some(l) = len {
                            let dn = self.emit_expr(l);
                            all_dims.push(dn);
                            dns.push(dn);
                        }
                        (
                            if *is_mut {
                                TypeKind::MutSlice
                            } else {
                                TypeKind::Slice
                            },
                            if *is_mut { IrMode::Aff } else { IrMode::Copy },
                            None,
                            None,
                            Some(et),
                            vec![],
                            dns,
                            None,
                        )
                    }
                    RefInner::Type(t) => {
                        let et = self.build_graph_type(t, all_dims, modes_trail, spans_trail);
                        (
                            if *is_mut {
                                TypeKind::MutRef
                            } else {
                                TypeKind::Ref
                            },
                            if *is_mut { IrMode::Aff } else { IrMode::Copy },
                            None,
                            None,
                            Some(et),
                            vec![],
                            vec![],
                            None,
                        )
                    }
                },
                BaseType::Ptr { is_mut, inner } => {
                    let et = self.build_graph_type(inner, all_dims, modes_trail, spans_trail);
                    (
                        if *is_mut {
                            TypeKind::MutPtr
                        } else {
                            TypeKind::Ptr
                        },
                        IrMode::Copy,
                        None,
                        None,
                        Some(et),
                        vec![],
                        vec![],
                        None,
                    )
                }
                BaseType::Array { elem, len } => {
                    let et = self.build_graph_type(elem, all_dims, modes_trail, spans_trail);
                    let em = self.types[et as usize].mode;
                    let dn = self.emit_expr(len);
                    all_dims.push(dn);
                    (TypeKind::Array, em, None, None, Some(et), vec![], vec![dn], None)
                }
                BaseType::Tuple(ts) => {
                    let mut pts = Vec::new();
                    let mut sup = IrMode::Copy;
                    for t in ts {
                        let pt = self.build_graph_type(t, all_dims, modes_trail, spans_trail);
                        let pm = self.types[pt as usize].mode;
                        if (pm as u8) > (sup as u8) {
                            sup = pm;
                        }
                        pts.push(pt);
                    }
                    (TypeKind::Tuple, sup, None, None, None, pts, vec![], None)
                }
                BaseType::Fn {
                    region,
                    params,
                    ret,
                } => {
                    let fn_r = region
                        .as_ref()
                        .map(|r| self.ensure_region(r, ty.span, Some(self.cur_region)));
                    let mut pts = Vec::new();
                    for p in params {
                        pts.push(self.build_graph_type(p, all_dims, modes_trail, spans_trail));
                    }
                    let rt = ret
                        .as_ref()
                        .map(|r| self.build_graph_type(r, all_dims, modes_trail, spans_trail));
                    let m = if fn_r.is_some() || region_id.is_some() {
                        IrMode::Aff
                    } else {
                        IrMode::Copy
                    };
                    (TypeKind::Fn, m, None, None, rt, pts, vec![], fn_r)
                }
                BaseType::Named { path, type_args } => {
                    let joined = path.as_joined();
                    let mut pts = Vec::new();
                    for ta in type_args {
                        pts.push(self.build_graph_type(ta, all_dims, modes_trail, spans_trail));
                    }
                    let ns = Some(self.intern_str(&joined));
                    match joined.as_str() {
                        "bool" => (TypeKind::Bool, IrMode::Copy, ns, Some(1), None, pts, vec![], None),
                        "char" => (TypeKind::Char, IrMode::Copy, ns, Some(32), None, pts, vec![], None),
                        "str" => (TypeKind::Str, IrMode::Copy, ns, None, None, pts, vec![], None),
                        "i8" => (TypeKind::Int, IrMode::Copy, ns, Some(8), None, pts, vec![], None),
                        "i16" => (TypeKind::Int, IrMode::Copy, ns, Some(16), None, pts, vec![], None),
                        "i32" => (TypeKind::Int, IrMode::Copy, ns, Some(32), None, pts, vec![], None),
                        "i64" | "isize" => {
                            (TypeKind::Int, IrMode::Copy, ns, Some(64), None, pts, vec![], None)
                        }
                        "u8" => (TypeKind::UInt, IrMode::Copy, ns, Some(8), None, pts, vec![], None),
                        "u16" => (TypeKind::UInt, IrMode::Copy, ns, Some(16), None, pts, vec![], None),
                        "u32" => (TypeKind::UInt, IrMode::Copy, ns, Some(32), None, pts, vec![], None),
                        "u64" | "usize" => {
                            (TypeKind::UInt, IrMode::Copy, ns, Some(64), None, pts, vec![], None)
                        }
                        "f16" => (TypeKind::Float, IrMode::Copy, ns, Some(16), None, pts, vec![], None),
                        "f32" => (TypeKind::Float, IrMode::Copy, ns, Some(32), None, pts, vec![], None),
                        "f64" => (TypeKind::Float, IrMode::Copy, ns, Some(64), None, pts, vec![], None),
                        _ => (TypeKind::Named, IrMode::Aff, ns, None, None, pts, vec![], None),
                    }
                }
            };

        if let Some(m) = ty.mode {
            mode = match m {
                Mode::Copy => IrMode::Copy,
                Mode::Aff => IrMode::Aff,
                Mode::Lin => IrMode::Lin,
            };
        }

        let id = self.types.len() as u32;
        self.types.push(GraphType {
            id,
            mode,
            kind,
            region_id: region_id.or(extra_region),
            name_str,
            bit_width,
            elem_type,
            param_types,
            dim_nodes,
        });
        id
    }

    fn emit_cast_type_ref(&mut self, ct: &CastType, span: Span) -> u32 {
        fn to_type_expr(ct: &CastType, span: Span) -> TypeExpr {
            match ct {
                CastType::Path(p) => TypeExpr {
                    id: NodeId(0),
                    span: p.span,
                    mode: None,
                    base: BaseType::Named {
                        path: p.clone(),
                        type_args: Vec::new(),
                    },
                    region: None,
                },
                CastType::Ptr { is_mut, inner } => TypeExpr {
                    id: NodeId(0),
                    span,
                    mode: None,
                    base: BaseType::Ptr {
                        is_mut: *is_mut,
                        inner: Box::new(to_type_expr(inner, span)),
                    },
                    region: None,
                },
                CastType::Paren(t) => (**t).clone(),
            }
        }
        let te = to_type_expr(ct, span);
        self.emit_synthetic_type_ref(&te)
    }

    fn emit_param(&mut self, p: &Param) -> u32 {
        let flags = u32::from(p.is_mut);
        let nid = self.alloc_node(Some(p.id), NodeKind::Param, p.span, Some(&p.name), None, flags);
        let tr = self.emit_type_ref(&p.ty);
        self.add_edge(nid, tr, EdgeKind::AstChild, EdgeSlot::TypeRef, 0);
        nid
    }

    fn emit_fn_sig(&mut self, sig: &FnSig, kind: NodeKind, is_pub: bool) -> u32 {
        let flags = u32::from(is_pub);
        let nid = self.alloc_node(
            Some(sig.id),
            kind,
            sig.span,
            Some(&sig.name),
            sig.in_region.as_deref(),
            flags,
        );
        for (i, tp) in sig.type_params.iter().enumerate() {
            let tpid = self.emit_type_param(tp);
            self.add_edge(nid, tpid, EdgeKind::AstChild, EdgeSlot::TypeParam, i as u16);
        }
        for (i, p) in sig.params.iter().enumerate() {
            let pid = self.emit_param(p);
            self.add_edge(nid, pid, EdgeKind::AstChild, EdgeSlot::Param, i as u16);
        }
        if let Some(r) = &sig.ret_type {
            let rid = self.emit_type_ref(r);
            self.add_edge(nid, rid, EdgeKind::AstChild, EdgeSlot::RetType, 0);
        }
        nid
    }

    fn emit_item(&mut self, item: &Item) -> u32 {
        let pub_bit = u32::from(item.is_pub);
        match &item.body {
            ItemBody::Mod { name } => {
                let nid = self.alloc_node(Some(item.id), NodeKind::Mod, item.span, Some(name), None, pub_bit);
                self.emit_attrs(nid, &item.attrs);
                nid
            }
            ItemBody::Use(up) => {
                let path_s = up.path.as_joined();
                let aux = up.group.as_ref().map(|g| g.join(","));
                let pspan = self.intern_span(up.path.span);
                let nid = self.alloc_node(
                    Some(item.id),
                    NodeKind::Use,
                    item.span,
                    Some(&path_s),
                    aux.as_deref(),
                    pub_bit | FLAG_SUBSPAN,
                );
                self.nodes[nid as usize].imm_u64 = Some(pspan as u64);
                self.emit_attrs(nid, &item.attrs);
                nid
            }
            ItemBody::Const { name, ty, value } => {
                let nid = self.alloc_node(Some(item.id), NodeKind::Const, item.span, Some(name), None, pub_bit);
                self.emit_attrs(nid, &item.attrs);
                let tr = self.emit_type_ref(ty);
                self.add_edge(nid, tr, EdgeKind::AstChild, EdgeSlot::TypeRef, 0);
                let init = self.emit_expr(value);
                self.add_edge(nid, init, EdgeKind::AstChild, EdgeSlot::Init, 0);
                nid
            }
            ItemBody::TypeAlias {
                name,
                type_params,
                ty,
            } => {
                let nid = self.alloc_node(
                    Some(item.id),
                    NodeKind::TypeAlias,
                    item.span,
                    Some(name),
                    None,
                    pub_bit,
                );
                self.emit_attrs(nid, &item.attrs);
                for (i, tp) in type_params.iter().enumerate() {
                    let tpid = self.emit_type_param(tp);
                    self.add_edge(nid, tpid, EdgeKind::AstChild, EdgeSlot::TypeParam, i as u16);
                }
                let tr = self.emit_type_ref(ty);
                self.add_edge(nid, tr, EdgeKind::AstChild, EdgeSlot::TypeRef, 0);
                nid
            }
            ItemBody::Struct(s) => {
                let flags = pub_bit | (Self::mode_to_bits(s.mode) << 1);
                let nid = self.alloc_node(
                    Some(item.id),
                    NodeKind::StructDecl,
                    item.span,
                    Some(&s.name),
                    None,
                    flags,
                );
                self.emit_attrs(nid, &item.attrs);
                for (i, tp) in s.type_params.iter().enumerate() {
                    let tpid = self.emit_type_param(tp);
                    self.add_edge(nid, tpid, EdgeKind::AstChild, EdgeSlot::TypeParam, i as u16);
                }
                for (i, f) in s.fields.iter().enumerate() {
                    let fid = self.alloc_node(
                        Some(f.id),
                        NodeKind::FieldDecl,
                        f.span,
                        Some(&f.name),
                        None,
                        u32::from(f.is_pub),
                    );
                    self.emit_attrs(fid, &f.attrs);
                    let tr = self.emit_type_ref(&f.ty);
                    self.add_edge(fid, tr, EdgeKind::AstChild, EdgeSlot::TypeRef, 0);
                    self.add_edge(nid, fid, EdgeKind::AstChild, EdgeSlot::Field, i as u16);
                }
                nid
            }
            ItemBody::SoaTable(s) => {
                let flags = pub_bit | (Self::mode_to_bits(s.mode) << 1);
                let nid = self.alloc_node(
                    Some(item.id),
                    NodeKind::SoaTableDecl,
                    item.span,
                    Some(&s.name),
                    None,
                    flags,
                );
                self.emit_attrs(nid, &item.attrs);
                for (i, tp) in s.type_params.iter().enumerate() {
                    let tpid = self.emit_type_param(tp);
                    self.add_edge(nid, tpid, EdgeKind::AstChild, EdgeSlot::TypeParam, i as u16);
                }
                for (i, f) in s.fields.iter().enumerate() {
                    let fflags = u32::from(f.is_pub) | (u32::from(f.is_cold) << 1);
                    let fid = self.alloc_node(
                        Some(f.id),
                        NodeKind::FieldDecl,
                        f.span,
                        Some(&f.name),
                        None,
                        fflags,
                    );
                    let tr = self.emit_type_ref(&f.ty);
                    self.add_edge(fid, tr, EdgeKind::AstChild, EdgeSlot::TypeRef, 0);
                    self.add_edge(nid, fid, EdgeKind::AstChild, EdgeSlot::Field, i as u16);
                }
                nid
            }
            ItemBody::Enum(e) => {
                let flags = pub_bit | (Self::mode_to_bits(e.mode) << 1);
                let nid = self.alloc_node(
                    Some(item.id),
                    NodeKind::EnumDecl,
                    item.span,
                    Some(&e.name),
                    None,
                    flags,
                );
                self.emit_attrs(nid, &item.attrs);
                for (i, tp) in e.type_params.iter().enumerate() {
                    let tpid = self.emit_type_param(tp);
                    self.add_edge(nid, tpid, EdgeKind::AstChild, EdgeSlot::TypeParam, i as u16);
                }
                for (i, v) in e.variants.iter().enumerate() {
                    let vid = self.alloc_node(
                        Some(v.id),
                        NodeKind::VariantDecl,
                        v.span,
                        Some(&v.name),
                        None,
                        0,
                    );
                    for (j, pt) in v.payload.iter().enumerate() {
                        let tr = self.emit_type_ref(pt);
                        self.add_edge(vid, tr, EdgeKind::AstChild, EdgeSlot::Payload, j as u16);
                    }
                    self.add_edge(nid, vid, EdgeKind::AstChild, EdgeSlot::Variant, i as u16);
                }
                nid
            }
            ItemBody::Fn(f) => {
                let nid = self.emit_fn_sig(&f.sig, NodeKind::FnDecl, item.is_pub);
                let sig_span_id = self.intern_span(f.sig.span);
                self.nodes[nid as usize].span_id = self.intern_span(item.span);
                self.nodes[nid as usize].flags |= FLAG_SUBSPAN;
                self.nodes[nid as usize].imm_u64 = Some(sig_span_id as u64);
                self.emit_attrs(nid, &item.attrs);
                for (i, cl) in f.contracts.iter().enumerate() {
                    let (ck, slot) = match cl.kind {
                        ContractKind::Requires => (NodeKind::ContractRequires, EdgeSlot::Requires),
                        ContractKind::Ensures => (NodeKind::ContractEnsures, EdgeSlot::Ensures),
                    };
                    let cid = self.alloc_node(Some(cl.id), ck, cl.span, None, None, 0);
                    let cond = self.emit_expr(&cl.expr);
                    self.add_edge(cid, cond, EdgeKind::AstChild, EdgeSlot::Cond, 0);
                    self.add_edge(nid, cid, EdgeKind::AstChild, slot, i as u16);
                }
                let body = self.emit_block(&f.body);
                self.add_edge(nid, body, EdgeKind::AstChild, EdgeSlot::Body, 0);
                nid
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
                let nid = self.emit_fn_sig(&sig, NodeKind::QKernelDecl, item.is_pub);
                let qk_span_id = self.intern_span(qk.span);
                self.nodes[nid as usize].span_id = self.intern_span(item.span);
                self.nodes[nid as usize].flags |= FLAG_SUBSPAN;
                self.nodes[nid as usize].imm_u64 = Some(qk_span_id as u64);
                self.emit_attrs(nid, &item.attrs);
                for (i, cl) in qk.contracts.iter().enumerate() {
                    let (ck, slot) = match cl.kind {
                        ContractKind::Requires => (NodeKind::ContractRequires, EdgeSlot::Requires),
                        ContractKind::Ensures => (NodeKind::ContractEnsures, EdgeSlot::Ensures),
                    };
                    let cid = self.alloc_node(Some(cl.id), ck, cl.span, None, None, 0);
                    let cond = self.emit_expr(&cl.expr);
                    self.add_edge(cid, cond, EdgeKind::AstChild, EdgeSlot::Cond, 0);
                    self.add_edge(nid, cid, EdgeKind::AstChild, slot, i as u16);
                }
                let body = self.emit_block(&qk.body);
                self.add_edge(nid, body, EdgeKind::AstChild, EdgeSlot::Body, 0);
                nid
            }
            ItemBody::Extern(ext) => {
                let flags = pub_bit | (u32::from(ext.is_braced) << 1);
                let nid = self.alloc_node(
                    Some(item.id),
                    NodeKind::ExternDecl,
                    item.span,
                    None,
                    Some(&ext.abi),
                    flags,
                );
                self.emit_attrs(nid, &item.attrs);
                for (i, sig) in ext.sigs.iter().enumerate() {
                    let fn_nid = self.emit_fn_sig(sig, NodeKind::ExternFn, false);
                    self.add_edge(nid, fn_nid, EdgeKind::AstChild, EdgeSlot::Item, i as u16);
                }
                nid
            }
        }
    }

    fn emit_block(&mut self, blk: &Block) -> u32 {
        let nid = self.alloc_node(Some(blk.id), NodeKind::Block, blk.span, None, None, 0);
        for (i, stmt) in blk.stmts.iter().enumerate() {
            let sid = self.emit_stmt(stmt);
            self.add_edge(nid, sid, EdgeKind::AstChild, EdgeSlot::Stmt, i as u16);
        }
        if let Some(tail) = &blk.tail {
            let tid = self.emit_tail_stmt(tail);
            self.add_edge(nid, tid, EdgeKind::AstChild, EdgeSlot::Tail, 0);
        }
        nid
    }

    fn emit_stmt(&mut self, stmt: &Stmt) -> u32 {
        match stmt {
            Stmt::Tail(ts) => self.emit_tail_stmt(ts),
            Stmt::ParBlock { id, span, attrs, body } => {
                let nid = self.alloc_node(Some(*id), NodeKind::ParBlock, *span, None, None, 0);
                self.emit_attrs(nid, attrs);
                let b = self.emit_block(body);
                self.add_edge(nid, b, EdgeKind::AstChild, EdgeSlot::Body, 0);
                nid
            }
            Stmt::ParFor {
                id,
                span,
                attrs,
                var_id,
                var,
                var_span,
                iter,
                body,
            } => {
                let nid = self.alloc_node(Some(*id), NodeKind::ParFor, *span, None, None, 0);
                self.emit_attrs(nid, attrs);
                let vid = self.alloc_node(Some(*var_id), NodeKind::Binding, *var_span, Some(var), None, 0);
                self.add_edge(nid, vid, EdgeKind::AstChild, EdgeSlot::IterVar, 0);
                let it = self.emit_expr(iter);
                self.add_edge(nid, it, EdgeKind::AstChild, EdgeSlot::IterRange, 0);
                let b = self.emit_block(body);
                self.add_edge(nid, b, EdgeKind::AstChild, EdgeSlot::Body, 0);
                nid
            }
            Stmt::For {
                id,
                span,
                attrs,
                var_id,
                var,
                var_span,
                iter,
                body,
            } => {
                let nid = self.alloc_node(Some(*id), NodeKind::For, *span, None, None, 0);
                self.emit_attrs(nid, attrs);
                let vid = self.alloc_node(Some(*var_id), NodeKind::Binding, *var_span, Some(var), None, 0);
                self.add_edge(nid, vid, EdgeKind::AstChild, EdgeSlot::IterVar, 0);
                let it = self.emit_expr(iter);
                self.add_edge(nid, it, EdgeKind::AstChild, EdgeSlot::IterRange, 0);
                let b = self.emit_block(body);
                self.add_edge(nid, b, EdgeKind::AstChild, EdgeSlot::Body, 0);
                nid
            }
            Stmt::While { id, span, cond, body } => {
                let nid = self.alloc_node(Some(*id), NodeKind::While, *span, None, None, 0);
                let c = self.emit_expr(cond);
                self.add_edge(nid, c, EdgeKind::AstChild, EdgeSlot::Cond, 0);
                let b = self.emit_block(body);
                self.add_edge(nid, b, EdgeKind::AstChild, EdgeSlot::Body, 0);
                nid
            }
            Stmt::Unsafe { id, span, body } => {
                let nid = self.alloc_node(Some(*id), NodeKind::UnsafeBlock, *span, None, None, 0);
                let b = self.emit_block(body);
                self.add_edge(nid, b, EdgeKind::AstChild, EdgeSlot::Body, 0);
                nid
            }
        }
    }

    fn emit_tail_stmt(&mut self, ts: &TailStmt) -> u32 {
        match ts {
            TailStmt::Let {
                id,
                span,
                attrs,
                is_mut,
                pattern,
                ty,
                init,
            } => {
                let flags = u32::from(*is_mut) | (u32::from(ty.is_some()) << 1);
                let nid = self.alloc_node(Some(*id), NodeKind::Let, *span, None, None, flags);
                self.emit_attrs(nid, attrs);
                let pat = self.emit_pattern(pattern);
                self.add_edge(nid, pat, EdgeKind::AstChild, EdgeSlot::Pattern, 0);
                if let Some(t) = ty {
                    let tr = self.emit_type_ref(t);
                    self.add_edge(nid, tr, EdgeKind::AstChild, EdgeSlot::TypeRef, 0);
                }
                let init_nid = self.emit_expr(init);
                self.add_edge(nid, init_nid, EdgeKind::AstChild, EdgeSlot::Init, 0);
                nid
            }
            TailStmt::Assign {
                id,
                span,
                lhs,
                op,
                rhs,
            } => {
                let nid = self.alloc_node(
                    Some(*id),
                    NodeKind::Assign,
                    *span,
                    Some(op.as_str()),
                    None,
                    0,
                );
                let l = self.emit_expr(lhs);
                let r = self.emit_expr(rhs);
                self.add_edge(nid, l, EdgeKind::AstChild, EdgeSlot::Lhs, 0);
                self.add_edge(nid, r, EdgeKind::AstChild, EdgeSlot::Rhs, 0);
                nid
            }
            TailStmt::Return { id, span, value } => {
                let nid = self.alloc_node(Some(*id), NodeKind::Return, *span, None, None, 0);
                if let Some(v) = value {
                    let vid = self.emit_expr(v);
                    self.add_edge(nid, vid, EdgeKind::AstChild, EdgeSlot::Value, 0);
                }
                nid
            }
            TailStmt::Break { id, span, value } => {
                let nid = self.alloc_node(Some(*id), NodeKind::Break, *span, None, None, 0);
                if let Some(v) = value {
                    let vid = self.emit_expr(v);
                    self.add_edge(nid, vid, EdgeKind::AstChild, EdgeSlot::Value, 0);
                }
                nid
            }
            TailStmt::Continue { id, span } => {
                self.alloc_node(Some(*id), NodeKind::Continue, *span, None, None, 0)
            }
            TailStmt::Invariant { id, span, cond } => {
                let nid = self.alloc_node(Some(*id), NodeKind::Invariant, *span, None, None, 0);
                let c = self.emit_expr(cond);
                self.add_edge(nid, c, EdgeKind::AstChild, EdgeSlot::Cond, 0);
                nid
            }
            TailStmt::Assert { id, span, cond } => {
                let nid = self.alloc_node(Some(*id), NodeKind::Assert, *span, None, None, 0);
                let c = self.emit_expr(cond);
                self.add_edge(nid, c, EdgeKind::AstChild, EdgeSlot::Cond, 0);
                nid
            }
            TailStmt::Expr(e) => self.emit_expr(e),
        }
    }

    fn emit_pattern(&mut self, pat: &Pattern) -> u32 {
        match &pat.kind {
            PatternKind::Wildcard => {
                self.alloc_node(Some(pat.id), NodeKind::Pattern, pat.span, None, None, 0)
            }
            PatternKind::Path(p) => {
                let joined = p.as_joined();
                let ps = self.intern_span(p.span);
                let nid = self.alloc_node(
                    Some(pat.id),
                    NodeKind::Pattern,
                    pat.span,
                    Some(&joined),
                    None,
                    1 | FLAG_SUBSPAN,
                );
                self.nodes[nid as usize].imm_u64 = Some(ps as u64);
                nid
            }
            PatternKind::VariantTuple { path, patterns } => {
                let joined = path.as_joined();
                let ps = self.intern_span(path.span);
                let nid = self.alloc_node(
                    Some(pat.id),
                    NodeKind::Pattern,
                    pat.span,
                    Some(&joined),
                    None,
                    2 | FLAG_SUBSPAN,
                );
                self.nodes[nid as usize].imm_u64 = Some(ps as u64);
                for (i, sub) in patterns.iter().enumerate() {
                    let sid = self.emit_pattern(sub);
                    self.add_edge(nid, sid, EdgeKind::AstChild, EdgeSlot::Payload, i as u16);
                }
                nid
            }
            PatternKind::Tuple(patterns) => {
                let nid = self.alloc_node(Some(pat.id), NodeKind::Pattern, pat.span, None, None, 3);
                for (i, sub) in patterns.iter().enumerate() {
                    let sid = self.emit_pattern(sub);
                    self.add_edge(nid, sid, EdgeKind::AstChild, EdgeSlot::Payload, i as u16);
                }
                nid
            }
            PatternKind::Int { value, suffix, raw } => {
                let nid = self.alloc_node(
                    Some(pat.id),
                    NodeKind::Pattern,
                    pat.span,
                    Some(raw),
                    suffix.as_deref(),
                    4,
                );
                self.nodes[nid as usize].imm_u64 = Some(*value);
                nid
            }
            PatternKind::Bool(b) => {
                let flags = 5 | (u32::from(*b) << 3);
                self.alloc_node(Some(pat.id), NodeKind::Pattern, pat.span, None, None, flags)
            }
            PatternKind::Char(ch) => {
                let nid = self.alloc_node(Some(pat.id), NodeKind::Pattern, pat.span, None, None, 6);
                self.nodes[nid as usize].imm_u64 = Some(*ch as u64);
                nid
            }
        }
    }

    fn emit_expr(&mut self, expr: &Expr) -> u32 {
        match &expr.kind {
            ExprKind::Literal(lit) => match lit {
                Literal::Int { value, suffix, raw } => {
                    let nid = self.alloc_node(
                        Some(expr.id),
                        NodeKind::Literal,
                        expr.span,
                        Some(raw),
                        suffix.as_deref(),
                        1,
                    );
                    self.nodes[nid as usize].imm_u64 = Some(*value);
                    nid
                }
                Literal::Float { value, suffix, raw } => {
                    let nid = self.alloc_node(
                        Some(expr.id),
                        NodeKind::Literal,
                        expr.span,
                        Some(raw),
                        suffix.as_deref(),
                        2,
                    );
                    self.nodes[nid as usize].imm_f64 = Some(*value);
                    nid
                }
                Literal::Bool(b) => {
                    let flags = 3 | (u32::from(*b) << 3);
                    self.alloc_node(Some(expr.id), NodeKind::Literal, expr.span, None, None, flags)
                }
                Literal::Str(s) => {
                    self.alloc_node(Some(expr.id), NodeKind::Literal, expr.span, Some(s), None, 4)
                }
                Literal::Char(ch) => {
                    let nid =
                        self.alloc_node(Some(expr.id), NodeKind::Literal, expr.span, None, None, 5);
                    self.nodes[nid as usize].imm_u64 = Some(*ch as u64);
                    nid
                }
            },
            ExprKind::Path(p) => {
                let joined = p.as_joined();
                self.alloc_node(
                    Some(expr.id),
                    NodeKind::PathRef,
                    expr.span,
                    Some(&joined),
                    None,
                    0,
                )
            }
            ExprKind::Unit => {
                self.alloc_node(Some(expr.id), NodeKind::TupleLit, expr.span, None, None, 0)
            }
            ExprKind::Tuple(elems) => {
                let nid =
                    self.alloc_node(Some(expr.id), NodeKind::TupleLit, expr.span, None, None, 1);
                for (i, e) in elems.iter().enumerate() {
                    let eid = self.emit_expr(e);
                    self.add_edge(nid, eid, EdgeKind::AstChild, EdgeSlot::Elem, i as u16);
                }
                nid
            }
            ExprKind::Array(elems) => {
                let nid =
                    self.alloc_node(Some(expr.id), NodeKind::ArrayLit, expr.span, None, None, 0);
                for (i, e) in elems.iter().enumerate() {
                    let eid = self.emit_expr(e);
                    self.add_edge(nid, eid, EdgeKind::AstChild, EdgeSlot::Elem, i as u16);
                }
                nid
            }
            ExprKind::Block(blk) => self.emit_block(blk),
            ExprKind::Region {
                name,
                name_span,
                body,
            } => {
                let prev = self.cur_region;
                let rid = self.regions.len() as u32;
                let name_str = self.intern_str(name);
                let r_span_id = self.intern_span(*name_span);
                self.regions.push(GraphRegion {
                    id: rid,
                    name_str,
                    parent_region: Some(prev),
                    span_id: r_span_id,
                });
                let prev_named = self.region_names.insert(name.clone(), rid);
                let nid = self.alloc_node(
                    Some(expr.id),
                    NodeKind::Region,
                    expr.span,
                    Some(name),
                    None,
                    0,
                );
                self.nodes[nid as usize].region_id = rid;
                self.cur_region = rid;
                let bid = self.emit_block(body);
                self.cur_region = prev;
                if let Some(old) = prev_named {
                    self.region_names.insert(name.clone(), old);
                } else {
                    self.region_names.remove(name);
                }
                self.add_edge(nid, bid, EdgeKind::AstChild, EdgeSlot::Body, 0);
                nid
            }
            ExprKind::Alloc {
                ty,
                size,
                in_region,
            } => {
                let nid = self.alloc_node(
                    Some(expr.id),
                    NodeKind::Alloc,
                    expr.span,
                    in_region.as_deref(),
                    None,
                    0,
                );
                let tr = self.emit_type_ref(ty);
                self.add_edge(nid, tr, EdgeKind::AstChild, EdgeSlot::TypeRef, 0);
                let sz = self.emit_expr(size);
                self.add_edge(nid, sz, EdgeKind::AstChild, EdgeSlot::Arg, 0);
                nid
            }
            ExprKind::QRegNew { dim } => {
                let nid =
                    self.alloc_node(Some(expr.id), NodeKind::QRegNew, expr.span, None, None, 0);
                let synth_ty = TypeExpr {
                    id: NodeId(0),
                    span: expr.span,
                    mode: None,
                    base: BaseType::QReg { dim: dim.clone() },
                    region: None,
                };
                let tr = self.emit_synthetic_type_ref(&synth_ty);
                self.add_edge(nid, tr, EdgeKind::AstChild, EdgeSlot::TypeRef, 0);
                nid
            }
            ExprKind::TensorNew {
                elem_ty,
                dims,
                args,
            } => {
                let nid =
                    self.alloc_node(Some(expr.id), NodeKind::TensorNew, expr.span, None, None, 0);
                let synth_ty = TypeExpr {
                    id: NodeId(0),
                    span: elem_ty.span,
                    mode: None,
                    base: BaseType::Tensor {
                        elem: Box::new(elem_ty.clone()),
                        dims: dims.clone(),
                    },
                    region: None,
                };
                let tr = self.emit_synthetic_type_ref(&synth_ty);
                self.add_edge(nid, tr, EdgeKind::AstChild, EdgeSlot::TypeRef, 0);
                for (i, a) in args.iter().enumerate() {
                    let aid = self.emit_arg(a);
                    self.add_edge(nid, aid, EdgeKind::AstChild, EdgeSlot::Arg, i as u16);
                }
                nid
            }
            ExprKind::MpsNew {
                elem_ty,
                length,
                chi,
                args,
            } => {
                let nid =
                    self.alloc_node(Some(expr.id), NodeKind::MpsNew, expr.span, None, None, 0);
                let synth_ty = TypeExpr {
                    id: NodeId(0),
                    span: elem_ty.span,
                    mode: None,
                    base: BaseType::Mps {
                        elem: Box::new(elem_ty.clone()),
                        length: length.clone(),
                        chi: chi.clone(),
                    },
                    region: None,
                };
                let tr = self.emit_synthetic_type_ref(&synth_ty);
                self.add_edge(nid, tr, EdgeKind::AstChild, EdgeSlot::TypeRef, 0);
                for (i, a) in args.iter().enumerate() {
                    let aid = self.emit_arg(a);
                    self.add_edge(nid, aid, EdgeKind::AstChild, EdgeSlot::Arg, i as u16);
                }
                nid
            }
            ExprKind::TensorContract { terms, out_indices } => {
                let out_csv = out_indices.join(",");
                let nid = self.alloc_node(
                    Some(expr.id),
                    NodeKind::TensorContract,
                    expr.span,
                    None,
                    Some(&out_csv),
                    0,
                );
                for (i, t) in terms.iter().enumerate() {
                    let idx_csv = t.indices.join(",");
                    let tid = self.alloc_node(
                        Some(t.id),
                        NodeKind::ContractTerm,
                        t.span,
                        Some(&t.tensor),
                        Some(&idx_csv),
                        0,
                    );
                    self.add_edge(nid, tid, EdgeKind::AstChild, EdgeSlot::Term, i as u16);
                }
                nid
            }
            ExprKind::Unary { op, expr: inner } => {
                let nid = self.alloc_node(
                    Some(expr.id),
                    NodeKind::UnaryOp,
                    expr.span,
                    Some(op.as_str()),
                    None,
                    0,
                );
                let lhs = self.emit_expr(inner);
                self.add_edge(nid, lhs, EdgeKind::AstChild, EdgeSlot::Lhs, 0);
                nid
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let nid = self.alloc_node(
                    Some(expr.id),
                    NodeKind::BinaryOp,
                    expr.span,
                    Some(op.as_str()),
                    None,
                    0,
                );
                let l = self.emit_expr(lhs);
                let r = self.emit_expr(rhs);
                self.add_edge(nid, l, EdgeKind::AstChild, EdgeSlot::Lhs, 0);
                self.add_edge(nid, r, EdgeKind::AstChild, EdgeSlot::Rhs, 0);
                nid
            }
            ExprKind::Range {
                inclusive,
                start,
                end,
            } => {
                let nid = self.alloc_node(
                    Some(expr.id),
                    NodeKind::Range,
                    expr.span,
                    None,
                    None,
                    u32::from(*inclusive),
                );
                let l = self.emit_expr(start);
                let r = self.emit_expr(end);
                self.add_edge(nid, l, EdgeKind::AstChild, EdgeSlot::Lhs, 0);
                self.add_edge(nid, r, EdgeKind::AstChild, EdgeSlot::Rhs, 0);
                nid
            }
            ExprKind::Cast { expr: inner, ty } => {
                let is_paren = matches!(ty, CastType::Paren(_));
                let nid = self.alloc_node(
                    Some(expr.id),
                    NodeKind::Cast,
                    expr.span,
                    None,
                    None,
                    u32::from(is_paren),
                );
                let l = self.emit_expr(inner);
                self.add_edge(nid, l, EdgeKind::AstChild, EdgeSlot::Lhs, 0);
                let tr = self.emit_cast_type_ref(ty, expr.span);
                self.add_edge(nid, tr, EdgeKind::AstChild, EdgeSlot::TypeRef, 0);
                nid
            }
            ExprKind::FieldAccess { target, field } => {
                let nid = self.alloc_node(
                    Some(expr.id),
                    NodeKind::FieldAccess,
                    expr.span,
                    Some(field),
                    None,
                    0,
                );
                let t = self.emit_expr(target);
                self.add_edge(nid, t, EdgeKind::AstChild, EdgeSlot::Target, 0);
                nid
            }
            ExprKind::Index { target, indices } => {
                let nid =
                    self.alloc_node(Some(expr.id), NodeKind::Index, expr.span, None, None, 0);
                let t = self.emit_expr(target);
                self.add_edge(nid, t, EdgeKind::AstChild, EdgeSlot::Target, 0);
                for (i, idx) in indices.iter().enumerate() {
                    let iid = self.emit_expr(idx);
                    self.add_edge(nid, iid, EdgeKind::AstChild, EdgeSlot::Index, i as u16);
                }
                nid
            }
            ExprKind::Call {
                callee,
                args,
                in_region,
            } => {
                let nid = self.alloc_node(
                    Some(expr.id),
                    NodeKind::Call,
                    expr.span,
                    None,
                    in_region.as_deref(),
                    0,
                );
                let t = self.emit_expr(callee);
                self.add_edge(nid, t, EdgeKind::AstChild, EdgeSlot::Target, 0);
                for (i, a) in args.iter().enumerate() {
                    let aid = self.emit_arg(a);
                    self.add_edge(nid, aid, EdgeKind::AstChild, EdgeSlot::Arg, i as u16);
                }
                nid
            }
            ExprKind::If { .. } => {
                let mut first_nid = None;
                let mut prev_nid: Option<u32> = None;
                let mut cur = expr;
                loop {
                    let ExprKind::If {
                        cond,
                        then_block,
                        else_branch,
                    } = &cur.kind
                    else {
                        let eid = self.emit_expr(cur);
                        if let Some(p) = prev_nid {
                            self.add_edge(p, eid, EdgeKind::AstChild, EdgeSlot::ElseBranch, 0);
                        }
                        break first_nid.unwrap_or(eid);
                    };
                    let nid = self.alloc_node(Some(cur.id), NodeKind::If, cur.span, None, None, 0);
                    if first_nid.is_none() {
                        first_nid = Some(nid);
                    }
                    if let Some(p) = prev_nid {
                        self.add_edge(p, nid, EdgeKind::AstChild, EdgeSlot::ElseBranch, 0);
                    }
                    let c = self.emit_expr(cond);
                    self.add_edge(nid, c, EdgeKind::AstChild, EdgeSlot::Cond, 0);
                    let tb = self.emit_block(then_block);
                    self.add_edge(nid, tb, EdgeKind::AstChild, EdgeSlot::ThenBranch, 0);
                    match else_branch {
                        Some(ElseBranch::Block(b)) => {
                            let eid = self.emit_block(b);
                            self.add_edge(nid, eid, EdgeKind::AstChild, EdgeSlot::ElseBranch, 0);
                            break first_nid.unwrap();
                        }
                        Some(ElseBranch::If(e)) => {
                            prev_nid = Some(nid);
                            cur = e;
                        }
                        None => break first_nid.unwrap(),
                    }
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                let nid =
                    self.alloc_node(Some(expr.id), NodeKind::Match, expr.span, None, None, 0);
                let sc = self.emit_expr(scrutinee);
                self.add_edge(nid, sc, EdgeKind::AstChild, EdgeSlot::Scrutinee, 0);
                for (i, arm) in arms.iter().enumerate() {
                    let aid =
                        self.alloc_node(Some(arm.id), NodeKind::MatchArm, arm.span, None, None, 0);
                    let pid = self.emit_pattern(&arm.pattern);
                    self.add_edge(aid, pid, EdgeKind::AstChild, EdgeSlot::Pattern, 0);
                    let bid = self.emit_expr(&arm.body);
                    self.add_edge(aid, bid, EdgeKind::AstChild, EdgeSlot::Body, 0);
                    self.add_edge(nid, aid, EdgeKind::AstChild, EdgeSlot::Arm, i as u16);
                }
                nid
            }
            ExprKind::ParReduce {
                op,
                init,
                var_id,
                var,
                var_span,
                iter,
                body,
            } => {
                let nid = self.alloc_node(
                    Some(expr.id),
                    NodeKind::ParReduce,
                    expr.span,
                    Some(op.as_str()),
                    None,
                    0,
                );
                let init_nid = self.emit_expr(init);
                self.add_edge(nid, init_nid, EdgeKind::AstChild, EdgeSlot::Init, 0);
                let vid = self.alloc_node(
                    Some(*var_id),
                    NodeKind::Binding,
                    *var_span,
                    Some(var),
                    None,
                    0,
                );
                self.add_edge(nid, vid, EdgeKind::AstChild, EdgeSlot::IterVar, 0);
                let it = self.emit_expr(iter);
                self.add_edge(nid, it, EdgeKind::AstChild, EdgeSlot::IterRange, 0);
                let b = self.emit_block(body);
                self.add_edge(nid, b, EdgeKind::AstChild, EdgeSlot::Body, 0);
                nid
            }
            ExprKind::Closure {
                zero_arg_or_or,
                params,
                body,
            } => {
                let nid = self.alloc_node(
                    Some(expr.id),
                    NodeKind::Closure,
                    expr.span,
                    None,
                    None,
                    u32::from(*zero_arg_or_or),
                );
                for (i, p) in params.iter().enumerate() {
                    let pid = self.alloc_node(
                        Some(p.id),
                        NodeKind::Binding,
                        p.span,
                        Some(&p.name),
                        None,
                        0,
                    );
                    self.add_edge(nid, pid, EdgeKind::AstChild, EdgeSlot::Param, i as u16);
                }
                let bid = self.emit_expr(body);
                self.add_edge(nid, bid, EdgeKind::AstChild, EdgeSlot::Body, 0);
                nid
            }
        }
    }
}

// ============================================================================
// Graph IR -> AST Reconstruction
// ============================================================================

pub fn graph_to_ast(ir: &GraphIr) -> Result<Program, GraphError> {
    let r = Reconstructor::new(ir)?;
    let mut prog = r.reconstruct_program()?;
    renumber_preorder(&mut prog);
    Ok(prog)
}

struct Reconstructor<'a> {
    ir: &'a GraphIr,
    children: HashMap<u32, Vec<&'a GraphEdge>>,
}

impl<'a> Reconstructor<'a> {
    fn new(ir: &'a GraphIr) -> Result<Self, GraphError> {
        let mut children: HashMap<u32, Vec<&'a GraphEdge>> = HashMap::new();
        for e in &ir.edges {
            if e.kind == EdgeKind::AstChild {
                children.entry(e.src).or_default().push(e);
            }
        }
        for list in children.values_mut() {
            list.sort_by_key(|e| (e.slot as u8, e.order));
        }
        Ok(Self { ir, children })
    }

    fn node(&self, id: u32) -> Result<&'a GraphNode, GraphError> {
        self.ir
            .nodes
            .get(id as usize)
            .ok_or_else(|| GraphError::InvalidGraph(format!("missing node {id}")))
    }

    fn str_at(&self, id: u32) -> Result<&'a str, GraphError> {
        self.ir
            .strings
            .get(id as usize)
            .map(String::as_str)
            .ok_or_else(|| GraphError::InvalidGraph(format!("missing string {id}")))
    }

    fn node_name(&self, n: &GraphNode) -> Result<String, GraphError> {
        let sid = n
            .op_or_name_str
            .ok_or_else(|| GraphError::InvalidGraph(format!("node {} missing name", n.id)))?;
        Ok(self.str_at(sid)?.to_string())
    }

    fn span(&self, span_id: u32) -> Result<Span, GraphError> {
        let gs = self
            .ir
            .spans
            .get(span_id as usize)
            .ok_or_else(|| GraphError::InvalidGraph(format!("missing span {span_id}")))?;
        let fs = self.str_at(gs.file_str)?;
        let file_id = fs
            .strip_prefix("file_")
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(0);
        Ok(Span::new(
            file_id,
            gs.start_byte,
            gs.end_byte,
            gs.line,
            gs.col,
        ))
    }

    fn slot_children(&self, src: u32, slot: EdgeSlot) -> Vec<u32> {
        let mut list: Vec<&GraphEdge> = self
            .children
            .get(&src)
            .map(|v| v.iter().copied().filter(|e| e.slot == slot).collect())
            .unwrap_or_default();
        list.sort_by_key(|e| e.order);
        list.into_iter().map(|e| e.dst).collect()
    }

    fn single_child(&self, src: u32, slot: EdgeSlot) -> Result<u32, GraphError> {
        self.slot_children(src, slot)
            .into_iter()
            .next()
            .ok_or_else(|| GraphError::InvalidGraph(format!("node {src} missing child {slot:?}")))
    }

    fn opt_child(&self, src: u32, slot: EdgeSlot) -> Option<u32> {
        self.slot_children(src, slot).into_iter().next()
    }

    fn bits_to_mode(bits: u32) -> Option<Mode> {
        match bits & 0x3 {
            1 => Some(Mode::Copy),
            2 => Some(Mode::Aff),
            3 => Some(Mode::Lin),
            _ => None,
        }
    }

    fn parse_path(s: &str, span: Span) -> Path {
        Path {
            span,
            segments: s.split("::").map(ToString::to_string).collect(),
        }
    }

    fn reconstruct_program(&self) -> Result<Program, GraphError> {
        let root_id = *self
            .ir
            .roots
            .first()
            .ok_or_else(|| GraphError::InvalidGraph("missing root".into()))?;
        let root = self.node(root_id)?;
        let span = self.span(root.span_id)?;
        let mut items = Vec::new();
        for cid in self.slot_children(root_id, EdgeSlot::Item) {
            items.push(self.reconstruct_item(cid)?);
        }
        Ok(Program {
            id: NodeId(root_id),
            span,
            items,
        })
    }

    fn reconstruct_attrs(&self, nid: u32) -> Result<Vec<Attr>, GraphError> {
        let mut out = Vec::new();
        for aid in self.slot_children(nid, EdgeSlot::Attr) {
            let n = self.node(aid)?;
            let span = self.span(n.span_id)?;
            let name = self.node_name(n)?;
            let mut args = Vec::new();
            for arg_id in self.slot_children(aid, EdgeSlot::Arg) {
                args.push(self.reconstruct_arg(arg_id)?);
            }
            out.push(Attr {
                id: NodeId(aid),
                span,
                name,
                args,
            });
        }
        Ok(out)
    }

    fn reconstruct_arg(&self, nid: u32) -> Result<Arg, GraphError> {
        let n = self.node(nid)?;
        let span = self.span(n.span_id)?;
        if n.kind == NodeKind::NamedArg {
            let name = self.node_name(n)?;
            let val_id = self.single_child(nid, EdgeSlot::Value)?;
            let value = self.reconstruct_expr(val_id)?;
            Ok(Arg {
                id: NodeId(nid),
                span,
                name: Some(name),
                value,
            })
        } else {
            let value = self.reconstruct_expr(nid)?;
            Ok(Arg {
                id: NodeId(nid),
                span,
                name: None,
                value,
            })
        }
    }

    fn reconstruct_type_param(&self, nid: u32) -> Result<TypeParam, GraphError> {
        let n = self.node(nid)?;
        let span = self.span(n.span_id)?;
        let name = self.node_name(n)?;
        if (n.flags & 1) != 0 {
            Ok(TypeParam {
                id: NodeId(nid),
                span,
                kind: TypeParamKind::Region { name },
            })
        } else {
            let mode = Self::bits_to_mode(n.flags >> 1);
            let bound = match n.aux_str {
                Some(s) => Some(self.str_at(s)?.to_string()),
                None => None,
            };
            Ok(TypeParam {
                id: NodeId(nid),
                span,
                kind: TypeParamKind::Type { mode, name, bound },
            })
        }
    }

    fn reconstruct_type_ref(&self, nid: u32) -> Result<TypeExpr, GraphError> {
        let n = self.node(nid)?;
        let span = self.span(n.span_id)?;
        let outer_mode = Self::bits_to_mode(n.flags);
        let inner_mode = Self::bits_to_mode(n.flags >> 2);
        let qreg_paren = (n.flags & (1 << 4)) != 0;
        let fn_region_inner = (n.flags & (1 << 5)) != 0;
        let mut modes_trail: Vec<Option<Mode>> = Vec::new();
        let mut spans_trail: Vec<(Span, Span)> = Vec::new();
        if let Some(s) = n.aux_str {
            let txt = self.str_at(s)?;
            for part in txt.split(';') {
                if let Some(mstr) = part.strip_prefix("m:") {
                    if !mstr.is_empty() {
                        modes_trail = mstr
                            .split(',')
                            .map(|t| Self::bits_to_mode(t.parse::<u32>().unwrap_or(0)))
                            .collect();
                    }
                } else if let Some(sstr) = part.strip_prefix("s:") {
                    if !sstr.is_empty() {
                        for pair in sstr.split(',') {
                            let mut it = pair.split('/');
                            let ts_id = it.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(n.span_id);
                            let ps_id = it.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(ts_id);
                            spans_trail.push((self.span(ts_id)?, self.span(ps_id)?));
                        }
                    }
                } else if !part.is_empty() {
                    modes_trail = part
                        .split(',')
                        .map(|t| Self::bits_to_mode(t.parse::<u32>().unwrap_or(0)))
                        .collect();
                }
            }
        }
        let mut trail_idx = 0usize;
        self.reconstruct_graph_type(
            n.type_id,
            NodeId(nid),
            span,
            outer_mode,
            inner_mode,
            qreg_paren,
            fn_region_inner,
            &modes_trail,
            &spans_trail,
            &mut trail_idx,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn reconstruct_graph_type(
        &self,
        tid: u32,
        node_id: NodeId,
        fallback_span: Span,
        outer_mode: Option<Mode>,
        inner_mode: Option<Mode>,
        qreg_paren: bool,
        fn_region_inner: bool,
        modes_trail: &[Option<Mode>],
        spans_trail: &[(Span, Span)],
        trail_idx: &mut usize,
        is_outer: bool,
    ) -> Result<TypeExpr, GraphError> {
        let gt = self
            .ir
            .types
            .get(tid as usize)
            .ok_or_else(|| GraphError::InvalidGraph(format!("missing type {tid}")))?;
        let trail_mode = modes_trail.get(*trail_idx).copied().flatten();
        let (ty_span, path_span) = spans_trail
            .get(*trail_idx)
            .copied()
            .unwrap_or((fallback_span, fallback_span));
        *trail_idx += 1;
        let span = if is_outer { fallback_span } else { ty_span };
        let mode = if is_outer {
            outer_mode.or(trail_mode)
        } else {
            trail_mode.or(if *trail_idx == 2 { inner_mode } else { None })
        };

        let region = match gt.region_id {
            Some(rid) => {
                let gr = self
                    .ir
                    .regions
                    .get(rid as usize)
                    .ok_or_else(|| GraphError::InvalidGraph(format!("missing region {rid}")))?;
                Some(self.str_at(gr.name_str)?.to_string())
            }
            None => None,
        };

        let mut outer_region = region.clone();
        let base = match gt.kind {
            TypeKind::Unit => BaseType::Unit,
            TypeKind::Bool | TypeKind::Int | TypeKind::UInt | TypeKind::Float | TypeKind::Str
            | TypeKind::Char | TypeKind::Named => {
                let name = match gt.name_str {
                    Some(s) => self.str_at(s)?.to_string(),
                    None => match (gt.kind, gt.bit_width) {
                        (TypeKind::Int, Some(w)) => format!("i{w}"),
                        (TypeKind::UInt, Some(w)) => format!("u{w}"),
                        (TypeKind::Float, Some(w)) => format!("f{w}"),
                        _ => "unknown".to_string(),
                    },
                };
                let mut type_args = Vec::new();
                for &pt in &gt.param_types {
                    type_args.push(self.reconstruct_graph_type(
                        pt,
                        NodeId(0),
                        span,
                        None,
                        None,
                        false,
                        false,
                        modes_trail,
                        spans_trail,
                        trail_idx,
                        false,
                    )?);
                }
                BaseType::Named {
                    path: Self::parse_path(&name, path_span),
                    type_args,
                }
            }
            TypeKind::QBit => BaseType::QBit,
            TypeKind::QReg => {
                let dn = *gt
                    .dim_nodes
                    .first()
                    .ok_or_else(|| GraphError::InvalidGraph("qreg missing dim".into()))?;
                let dim = if qreg_paren {
                    ConstDim::Expr(Box::new(self.reconstruct_expr(dn)?))
                } else {
                    let dnode = self.node(dn)?;
                    let dspan = self.span(dnode.span_id)?;
                    match dnode.kind {
                        NodeKind::Literal => ConstDim::Int {
                            value: dnode.imm_u64.unwrap_or(0),
                            suffix: match dnode.aux_str {
                                Some(s) => Some(self.str_at(s)?.to_string()),
                                None => None,
                            },
                            raw: self.node_name(dnode)?,
                            span: dspan,
                        },
                        NodeKind::PathRef => ConstDim::Ident {
                            name: self.node_name(dnode)?,
                            span: dspan,
                        },
                        _ => ConstDim::Expr(Box::new(self.reconstruct_expr(dn)?)),
                    }
                };
                BaseType::QReg { dim }
            }
            TypeKind::Tensor => {
                let et = gt
                    .elem_type
                    .ok_or_else(|| GraphError::InvalidGraph("tensor missing elem".into()))?;
                let elem = self.reconstruct_graph_type(
                    et,
                    NodeId(0),
                    span,
                    None,
                    None,
                    false,
                    false,
                    modes_trail,
                    spans_trail,
                    trail_idx,
                    false,
                )?;
                let mut dims = Vec::new();
                for &dn in &gt.dim_nodes {
                    dims.push(self.reconstruct_expr(dn)?);
                }
                BaseType::Tensor {
                    elem: Box::new(elem),
                    dims,
                }
            }
            TypeKind::Mps => {
                let et = gt
                    .elem_type
                    .ok_or_else(|| GraphError::InvalidGraph("mps missing elem".into()))?;
                let elem = self.reconstruct_graph_type(
                    et,
                    NodeId(0),
                    span,
                    None,
                    None,
                    false,
                    false,
                    modes_trail,
                    spans_trail,
                    trail_idx,
                    false,
                )?;
                if gt.dim_nodes.len() < 2 {
                    return Err(GraphError::InvalidGraph("mps requires 2 dim nodes".into()));
                }
                let length = self.reconstruct_expr(gt.dim_nodes[0])?;
                let chi = self.reconstruct_expr(gt.dim_nodes[1])?;
                BaseType::Mps {
                    elem: Box::new(elem),
                    length: Box::new(length),
                    chi: Box::new(chi),
                }
            }
            TypeKind::Slice | TypeKind::MutSlice => {
                let is_mut = gt.kind == TypeKind::MutSlice;
                let et = gt
                    .elem_type
                    .ok_or_else(|| GraphError::InvalidGraph("slice missing elem".into()))?;
                let elem = self.reconstruct_graph_type(
                    et,
                    NodeId(0),
                    span,
                    None,
                    None,
                    false,
                    false,
                    modes_trail,
                    spans_trail,
                    trail_idx,
                    false,
                )?;
                let len = if let Some(&dn) = gt.dim_nodes.first() {
                    Some(Box::new(self.reconstruct_expr(dn)?))
                } else {
                    None
                };
                BaseType::Ref {
                    is_mut,
                    inner: Box::new(RefInner::Slice {
                        elem: Box::new(elem),
                        len,
                    }),
                }
            }
            TypeKind::Ref | TypeKind::MutRef => {
                let is_mut = gt.kind == TypeKind::MutRef;
                let et = gt
                    .elem_type
                    .ok_or_else(|| GraphError::InvalidGraph("ref missing elem".into()))?;
                let inner = self.reconstruct_graph_type(
                    et,
                    NodeId(0),
                    span,
                    None,
                    inner_mode,
                    false,
                    false,
                    modes_trail,
                    spans_trail,
                    trail_idx,
                    false,
                )?;
                BaseType::Ref {
                    is_mut,
                    inner: Box::new(RefInner::Type(Box::new(inner))),
                }
            }
            TypeKind::Ptr | TypeKind::MutPtr => {
                let is_mut = gt.kind == TypeKind::MutPtr;
                let et = gt
                    .elem_type
                    .ok_or_else(|| GraphError::InvalidGraph("ptr missing elem".into()))?;
                let inner = self.reconstruct_graph_type(
                    et,
                    NodeId(0),
                    span,
                    None,
                    inner_mode,
                    false,
                    false,
                    modes_trail,
                    spans_trail,
                    trail_idx,
                    false,
                )?;
                BaseType::Ptr {
                    is_mut,
                    inner: Box::new(inner),
                }
            }
            TypeKind::Array => {
                let et = gt
                    .elem_type
                    .ok_or_else(|| GraphError::InvalidGraph("array missing elem".into()))?;
                let elem = self.reconstruct_graph_type(
                    et,
                    NodeId(0),
                    span,
                    None,
                    None,
                    false,
                    false,
                    modes_trail,
                    spans_trail,
                    trail_idx,
                    false,
                )?;
                let dn = *gt
                    .dim_nodes
                    .first()
                    .ok_or_else(|| GraphError::InvalidGraph("array missing len".into()))?;
                let len = self.reconstruct_expr(dn)?;
                BaseType::Array {
                    elem: Box::new(elem),
                    len: Box::new(len),
                }
            }
            TypeKind::Tuple => {
                let mut ts = Vec::new();
                for &pt in &gt.param_types {
                    ts.push(self.reconstruct_graph_type(
                        pt,
                        NodeId(0),
                        span,
                        None,
                        None,
                        false,
                        false,
                        modes_trail,
                        spans_trail,
                        trail_idx,
                        false,
                    )?);
                }
                BaseType::Tuple(ts)
            }
            TypeKind::Fn => {
                let mut params = Vec::new();
                for &pt in &gt.param_types {
                    params.push(self.reconstruct_graph_type(
                        pt,
                        NodeId(0),
                        span,
                        None,
                        None,
                        false,
                        false,
                        modes_trail,
                        spans_trail,
                        trail_idx,
                        false,
                    )?);
                }
                let ret = if let Some(rt) = gt.elem_type {
                    Some(Box::new(self.reconstruct_graph_type(
                        rt,
                        NodeId(0),
                        span,
                        None,
                        None,
                        false,
                        false,
                        modes_trail,
                        spans_trail,
                        trail_idx,
                        false,
                    )?))
                } else {
                    None
                };
                let fn_reg = if fn_region_inner {
                    outer_region.take()
                } else {
                    None
                };
                BaseType::Fn {
                    region: fn_reg,
                    params,
                    ret,
                }
            }
            _ => {
                return Err(GraphError::InvalidGraph(format!(
                    "unsupported TypeKind in TypeRef: {:?}",
                    gt.kind
                )))
            }
        };

        Ok(TypeExpr {
            id: node_id,
            span,
            mode,
            base,
            region: outer_region,
        })
    }

    fn reconstruct_cast_type(&self, tr_nid: u32) -> Result<CastType, GraphError> {
        let n = self.node(tr_nid)?;
        let is_paren = false;
        let _ = is_paren;
        let te = self.reconstruct_type_ref(tr_nid)?;
        fn from_type_expr(te: TypeExpr) -> CastType {
            match te.base {
                BaseType::Named { path, .. } if te.mode.is_none() && te.region.is_none() => {
                    CastType::Path(path)
                }
                BaseType::Ptr { is_mut, inner } => CastType::Ptr {
                    is_mut,
                    inner: Box::new(from_type_expr(*inner)),
                },
                _ => CastType::Paren(Box::new(te)),
            }
        }
        let _ = n;
        Ok(from_type_expr(te))
    }

    fn reconstruct_param(&self, nid: u32) -> Result<Param, GraphError> {
        let n = self.node(nid)?;
        let span = self.span(n.span_id)?;
        let name = self.node_name(n)?;
        let is_mut = (n.flags & 1) != 0;
        let tr = self.single_child(nid, EdgeSlot::TypeRef)?;
        let ty = self.reconstruct_type_ref(tr)?;
        Ok(Param {
            id: NodeId(nid),
            span,
            is_mut,
            name,
            ty,
        })
    }

    fn reconstruct_fn_sig(&self, nid: u32) -> Result<FnSig, GraphError> {
        let n = self.node(nid)?;
        let span = if (n.flags & FLAG_SUBSPAN) != 0 {
            if let Some(sid) = n.imm_u64 {
                self.span(sid as u32)?
            } else {
                self.span(n.span_id)?
            }
        } else {
            self.span(n.span_id)?
        };
        let name = self.node_name(n)?;
        let in_region = match n.aux_str {
            Some(s) => Some(self.str_at(s)?.to_string()),
            None => None,
        };
        let mut type_params = Vec::new();
        for tpid in self.slot_children(nid, EdgeSlot::TypeParam) {
            type_params.push(self.reconstruct_type_param(tpid)?);
        }
        let mut params = Vec::new();
        for pid in self.slot_children(nid, EdgeSlot::Param) {
            params.push(self.reconstruct_param(pid)?);
        }
        let ret_type = match self.opt_child(nid, EdgeSlot::RetType) {
            Some(rid) => Some(self.reconstruct_type_ref(rid)?),
            None => None,
        };
        Ok(FnSig {
            id: NodeId(nid),
            span,
            name,
            type_params,
            params,
            in_region,
            ret_type,
        })
    }

    fn reconstruct_contracts(&self, nid: u32) -> Result<Vec<ContractClause>, GraphError> {
        let mut out = Vec::new();
        let mut edges: Vec<&GraphEdge> = self
            .children
            .get(&nid)
            .map(|v| {
                v.iter()
                    .copied()
                    .filter(|e| matches!(e.slot, EdgeSlot::Requires | EdgeSlot::Ensures))
                    .collect()
            })
            .unwrap_or_default();
        edges.sort_by_key(|e| e.order);
        for e in edges {
            let cn = self.node(e.dst)?;
            let span = self.span(cn.span_id)?;
            let kind = match cn.kind {
                NodeKind::ContractRequires => ContractKind::Requires,
                NodeKind::ContractEnsures => ContractKind::Ensures,
                _ => return Err(GraphError::InvalidGraph("invalid contract node".into())),
            };
            let cond_id = self.single_child(e.dst, EdgeSlot::Cond)?;
            let expr = self.reconstruct_expr(cond_id)?;
            out.push(ContractClause {
                id: NodeId(e.dst),
                span,
                kind,
                expr,
            });
        }
        Ok(out)
    }

    fn reconstruct_item(&self, nid: u32) -> Result<Item, GraphError> {
        let n = self.node(nid)?;
        let span = self.span(n.span_id)?;
        let is_pub = (n.flags & 1) != 0;
        let attrs = self.reconstruct_attrs(nid)?;

        let body = match n.kind {
            NodeKind::Mod => ItemBody::Mod {
                name: self.node_name(n)?,
            },
            NodeKind::Use => {
                let path_s = self.node_name(n)?;
                let pspan = if (n.flags & FLAG_SUBSPAN) != 0 {
                    if let Some(sid) = n.imm_u64 {
                        self.span(sid as u32)?
                    } else {
                        span
                    }
                } else {
                    span
                };
                let group = match n.aux_str {
                    Some(s) => Some(
                        self.str_at(s)?
                            .split(',')
                            .map(ToString::to_string)
                            .collect(),
                    ),
                    None => None,
                };
                ItemBody::Use(UsePath {
                    path: Self::parse_path(&path_s, pspan),
                    group,
                })
            }
            NodeKind::Const => {
                let name = self.node_name(n)?;
                let tr = self.single_child(nid, EdgeSlot::TypeRef)?;
                let ty = self.reconstruct_type_ref(tr)?;
                let init = self.single_child(nid, EdgeSlot::Init)?;
                let value = self.reconstruct_expr(init)?;
                ItemBody::Const { name, ty, value }
            }
            NodeKind::TypeAlias => {
                let name = self.node_name(n)?;
                let mut type_params = Vec::new();
                for tpid in self.slot_children(nid, EdgeSlot::TypeParam) {
                    type_params.push(self.reconstruct_type_param(tpid)?);
                }
                let tr = self.single_child(nid, EdgeSlot::TypeRef)?;
                let ty = self.reconstruct_type_ref(tr)?;
                ItemBody::TypeAlias {
                    name,
                    type_params,
                    ty,
                }
            }
            NodeKind::StructDecl => {
                let name = self.node_name(n)?;
                let mode = Self::bits_to_mode(n.flags >> 1);
                let mut type_params = Vec::new();
                for tpid in self.slot_children(nid, EdgeSlot::TypeParam) {
                    type_params.push(self.reconstruct_type_param(tpid)?);
                }
                let mut fields = Vec::new();
                for fid in self.slot_children(nid, EdgeSlot::Field) {
                    let fn_node = self.node(fid)?;
                    let fspan = self.span(fn_node.span_id)?;
                    let fpub = (fn_node.flags & 1) != 0;
                    let fname = self.node_name(fn_node)?;
                    let fattrs = self.reconstruct_attrs(fid)?;
                    let tr = self.single_child(fid, EdgeSlot::TypeRef)?;
                    let fty = self.reconstruct_type_ref(tr)?;
                    fields.push(FieldDecl {
                        id: NodeId(fid),
                        span: fspan,
                        attrs: fattrs,
                        is_pub: fpub,
                        name: fname,
                        ty: fty,
                    });
                }
                ItemBody::Struct(StructDecl {
                    mode,
                    name,
                    type_params,
                    fields,
                })
            }
            NodeKind::SoaTableDecl => {
                let name = self.node_name(n)?;
                let mode = Self::bits_to_mode(n.flags >> 1);
                let mut type_params = Vec::new();
                for tpid in self.slot_children(nid, EdgeSlot::TypeParam) {
                    type_params.push(self.reconstruct_type_param(tpid)?);
                }
                let mut fields = Vec::new();
                for fid in self.slot_children(nid, EdgeSlot::Field) {
                    let fn_node = self.node(fid)?;
                    let fspan = self.span(fn_node.span_id)?;
                    let fpub = (fn_node.flags & 1) != 0;
                    let fcold = (fn_node.flags & 2) != 0;
                    let fname = self.node_name(fn_node)?;
                    let tr = self.single_child(fid, EdgeSlot::TypeRef)?;
                    let fty = self.reconstruct_type_ref(tr)?;
                    fields.push(SoaFieldDecl {
                        id: NodeId(fid),
                        span: fspan,
                        is_cold: fcold,
                        is_pub: fpub,
                        name: fname,
                        ty: fty,
                    });
                }
                ItemBody::SoaTable(SoaTableDecl {
                    mode,
                    name,
                    type_params,
                    fields,
                })
            }
            NodeKind::EnumDecl => {
                let name = self.node_name(n)?;
                let mode = Self::bits_to_mode(n.flags >> 1);
                let mut type_params = Vec::new();
                for tpid in self.slot_children(nid, EdgeSlot::TypeParam) {
                    type_params.push(self.reconstruct_type_param(tpid)?);
                }
                let mut variants = Vec::new();
                for vid in self.slot_children(nid, EdgeSlot::Variant) {
                    let vn = self.node(vid)?;
                    let vspan = self.span(vn.span_id)?;
                    let vname = self.node_name(vn)?;
                    let mut payload = Vec::new();
                    for pid in self.slot_children(vid, EdgeSlot::Payload) {
                        payload.push(self.reconstruct_type_ref(pid)?);
                    }
                    variants.push(VariantDecl {
                        id: NodeId(vid),
                        span: vspan,
                        name: vname,
                        payload,
                    });
                }
                ItemBody::Enum(EnumDecl {
                    mode,
                    name,
                    type_params,
                    variants,
                })
            }
            NodeKind::FnDecl => {
                let sig = self.reconstruct_fn_sig(nid)?;
                let contracts = self.reconstruct_contracts(nid)?;
                let bid = self.single_child(nid, EdgeSlot::Body)?;
                let body = self.reconstruct_block(bid)?;
                ItemBody::Fn(FnDecl {
                    sig,
                    contracts,
                    body,
                })
            }
            NodeKind::QKernelDecl => {
                let sig = self.reconstruct_fn_sig(nid)?;
                let contracts = self.reconstruct_contracts(nid)?;
                let bid = self.single_child(nid, EdgeSlot::Body)?;
                let body = self.reconstruct_block(bid)?;
                ItemBody::QKernel(QKernelDecl {
                    id: NodeId(nid),
                    span: sig.span,
                    name: sig.name,
                    params: sig.params,
                    ret_type: sig.ret_type,
                    contracts,
                    body,
                })
            }
            NodeKind::ExternDecl => {
                let abi = match n.aux_str {
                    Some(s) => self.str_at(s)?.to_string(),
                    None => "C".to_string(),
                };
                let is_braced = (n.flags & 2) != 0;
                let mut sigs = Vec::new();
                for sid in self.slot_children(nid, EdgeSlot::Item) {
                    sigs.push(self.reconstruct_fn_sig(sid)?);
                }
                ItemBody::Extern(ExternDecl {
                    abi,
                    is_braced,
                    sigs,
                })
            }
            other => {
                return Err(GraphError::InvalidGraph(format!(
                    "unexpected top-level node kind {other:?}"
                )))
            }
        };

        Ok(Item {
            id: NodeId(nid),
            span,
            attrs,
            is_pub,
            body,
        })
    }

    fn reconstruct_block(&self, nid: u32) -> Result<Block, GraphError> {
        let n = self.node(nid)?;
        let span = self.span(n.span_id)?;
        let mut stmts = Vec::new();
        for sid in self.slot_children(nid, EdgeSlot::Stmt) {
            stmts.push(self.reconstruct_stmt(sid)?);
        }
        let tail = match self.opt_child(nid, EdgeSlot::Tail) {
            Some(tid) => Some(Box::new(self.reconstruct_tail_stmt(tid)?)),
            None => None,
        };
        Ok(Block {
            id: NodeId(nid),
            span,
            stmts,
            tail,
        })
    }

    fn reconstruct_stmt(&self, nid: u32) -> Result<Stmt, GraphError> {
        let n = self.node(nid)?;
        let span = self.span(n.span_id)?;
        match n.kind {
            NodeKind::ParBlock => {
                let attrs = self.reconstruct_attrs(nid)?;
                let bid = self.single_child(nid, EdgeSlot::Body)?;
                let body = self.reconstruct_block(bid)?;
                Ok(Stmt::ParBlock {
                    id: NodeId(nid),
                    span,
                    attrs,
                    body,
                })
            }
            NodeKind::ParFor => {
                let attrs = self.reconstruct_attrs(nid)?;
                let vid = self.single_child(nid, EdgeSlot::IterVar)?;
                let vn = self.node(vid)?;
                let var = self.node_name(vn)?;
                let var_span = self.span(vn.span_id)?;
                let iid = self.single_child(nid, EdgeSlot::IterRange)?;
                let iter = self.reconstruct_expr(iid)?;
                let bid = self.single_child(nid, EdgeSlot::Body)?;
                let body = self.reconstruct_block(bid)?;
                Ok(Stmt::ParFor {
                    id: NodeId(nid),
                    span,
                    attrs,
                    var_id: NodeId(vid),
                    var,
                    var_span,
                    iter,
                    body,
                })
            }
            NodeKind::For => {
                let attrs = self.reconstruct_attrs(nid)?;
                let vid = self.single_child(nid, EdgeSlot::IterVar)?;
                let vn = self.node(vid)?;
                let var = self.node_name(vn)?;
                let var_span = self.span(vn.span_id)?;
                let iid = self.single_child(nid, EdgeSlot::IterRange)?;
                let iter = self.reconstruct_expr(iid)?;
                let bid = self.single_child(nid, EdgeSlot::Body)?;
                let body = self.reconstruct_block(bid)?;
                Ok(Stmt::For {
                    id: NodeId(nid),
                    span,
                    attrs,
                    var_id: NodeId(vid),
                    var,
                    var_span,
                    iter,
                    body,
                })
            }
            NodeKind::While => {
                let cid = self.single_child(nid, EdgeSlot::Cond)?;
                let cond = self.reconstruct_expr(cid)?;
                let bid = self.single_child(nid, EdgeSlot::Body)?;
                let body = self.reconstruct_block(bid)?;
                Ok(Stmt::While {
                    id: NodeId(nid),
                    span,
                    cond,
                    body,
                })
            }
            NodeKind::UnsafeBlock => {
                let bid = self.single_child(nid, EdgeSlot::Body)?;
                let body = self.reconstruct_block(bid)?;
                Ok(Stmt::Unsafe {
                    id: NodeId(nid),
                    span,
                    body,
                })
            }
            _ => Ok(Stmt::Tail(self.reconstruct_tail_stmt(nid)?)),
        }
    }

    fn reconstruct_tail_stmt(&self, nid: u32) -> Result<TailStmt, GraphError> {
        let n = self.node(nid)?;
        let span = self.span(n.span_id)?;
        match n.kind {
            NodeKind::Let => {
                let is_mut = (n.flags & 1) != 0;
                let attrs = self.reconstruct_attrs(nid)?;
                let pid = self.single_child(nid, EdgeSlot::Pattern)?;
                let pattern = self.reconstruct_pattern(pid)?;
                let ty = match self.opt_child(nid, EdgeSlot::TypeRef) {
                    Some(tr) => Some(self.reconstruct_type_ref(tr)?),
                    None => None,
                };
                let init_id = self.single_child(nid, EdgeSlot::Init)?;
                let init = self.reconstruct_expr(init_id)?;
                Ok(TailStmt::Let {
                    id: NodeId(nid),
                    span,
                    attrs,
                    is_mut,
                    pattern,
                    ty,
                    init,
                })
            }
            NodeKind::Assign => {
                let op_s = self.node_name(n)?;
                let op = AssignOp::from_str(&op_s)
                    .ok_or_else(|| GraphError::InvalidGraph(format!("bad assign op {op_s}")))?;
                let l = self.single_child(nid, EdgeSlot::Lhs)?;
                let r = self.single_child(nid, EdgeSlot::Rhs)?;
                let lhs = self.reconstruct_expr(l)?;
                let rhs = self.reconstruct_expr(r)?;
                Ok(TailStmt::Assign {
                    id: NodeId(nid),
                    span,
                    lhs,
                    op,
                    rhs,
                })
            }
            NodeKind::Return => {
                let value = match self.opt_child(nid, EdgeSlot::Value) {
                    Some(vid) => Some(self.reconstruct_expr(vid)?),
                    None => None,
                };
                Ok(TailStmt::Return {
                    id: NodeId(nid),
                    span,
                    value,
                })
            }
            NodeKind::Break => {
                let value = match self.opt_child(nid, EdgeSlot::Value) {
                    Some(vid) => Some(self.reconstruct_expr(vid)?),
                    None => None,
                };
                Ok(TailStmt::Break {
                    id: NodeId(nid),
                    span,
                    value,
                })
            }
            NodeKind::Continue => Ok(TailStmt::Continue {
                id: NodeId(nid),
                span,
            }),
            NodeKind::Invariant => {
                let cid = self.single_child(nid, EdgeSlot::Cond)?;
                let cond = self.reconstruct_expr(cid)?;
                Ok(TailStmt::Invariant {
                    id: NodeId(nid),
                    span,
                    cond,
                })
            }
            NodeKind::Assert => {
                let cid = self.single_child(nid, EdgeSlot::Cond)?;
                let cond = self.reconstruct_expr(cid)?;
                Ok(TailStmt::Assert {
                    id: NodeId(nid),
                    span,
                    cond,
                })
            }
            _ => Ok(TailStmt::Expr(self.reconstruct_expr(nid)?)),
        }
    }

    fn reconstruct_pattern(&self, nid: u32) -> Result<Pattern, GraphError> {
        let n = self.node(nid)?;
        let span = self.span(n.span_id)?;
        let kind = match n.flags & 0x7 {
            0 => PatternKind::Wildcard,
            1 => {
                let name = self.node_name(n)?;
                let pspan = if (n.flags & FLAG_SUBSPAN) != 0 {
                    if let Some(sid) = n.imm_u64 {
                        self.span(sid as u32)?
                    } else {
                        span
                    }
                } else {
                    span
                };
                PatternKind::Path(Self::parse_path(&name, pspan))
            }
            2 => {
                let name = self.node_name(n)?;
                let pspan = if (n.flags & FLAG_SUBSPAN) != 0 {
                    if let Some(sid) = n.imm_u64 {
                        self.span(sid as u32)?
                    } else {
                        span
                    }
                } else {
                    span
                };
                let mut pats = Vec::new();
                for pid in self.slot_children(nid, EdgeSlot::Payload) {
                    pats.push(self.reconstruct_pattern(pid)?);
                }
                PatternKind::VariantTuple {
                    path: Self::parse_path(&name, pspan),
                    patterns: pats,
                }
            }
            3 => {
                let mut pats = Vec::new();
                for pid in self.slot_children(nid, EdgeSlot::Payload) {
                    pats.push(self.reconstruct_pattern(pid)?);
                }
                PatternKind::Tuple(pats)
            }
            4 => PatternKind::Int {
                value: n.imm_u64.unwrap_or(0),
                suffix: match n.aux_str {
                    Some(s) => Some(self.str_at(s)?.to_string()),
                    None => None,
                },
                raw: self.node_name(n)?,
            },
            5 => PatternKind::Bool(((n.flags >> 3) & 1) != 0),
            6 => {
                let ch = char::from_u32(n.imm_u64.unwrap_or(0) as u32)
                    .ok_or_else(|| GraphError::InvalidGraph("invalid char in pattern".into()))?;
                PatternKind::Char(ch)
            }
            other => {
                return Err(GraphError::InvalidGraph(format!(
                    "invalid pattern tag {other}"
                )))
            }
        };
        Ok(Pattern {
            id: NodeId(nid),
            span,
            kind,
        })
    }

    fn reconstruct_expr(&self, nid: u32) -> Result<Expr, GraphError> {
        let n = self.node(nid)?;
        let span = self.span(n.span_id)?;
        let kind = match n.kind {
            NodeKind::Literal => {
                let lit = match n.flags & 0x7 {
                    0 | 1 => Literal::Int {
                        value: n.imm_u64.unwrap_or_else(|| n.imm_i64.unwrap_or(0) as u64),
                        suffix: match n.aux_str {
                            Some(s) => Some(self.str_at(s)?.to_string()),
                            None => None,
                        },
                        raw: self.node_name(n)?,
                    },
                    2 => Literal::Float {
                        value: n.imm_f64.unwrap_or(0.0),
                        suffix: match n.aux_str {
                            Some(s) => Some(self.str_at(s)?.to_string()),
                            None => None,
                        },
                        raw: self.node_name(n)?,
                    },
                    3 => Literal::Bool(((n.flags >> 3) & 1) != 0),
                    4 => Literal::Str(self.node_name(n)?),
                    5 => {
                        let ch = char::from_u32(n.imm_u64.unwrap_or(0) as u32)
                            .ok_or_else(|| GraphError::InvalidGraph("invalid char lit".into()))?;
                        Literal::Char(ch)
                    }
                    other => {
                        return Err(GraphError::InvalidGraph(format!(
                            "invalid literal tag {other}"
                        )))
                    }
                };
                ExprKind::Literal(lit)
            }
            NodeKind::PathRef => ExprKind::Path(Self::parse_path(&self.node_name(n)?, span)),
            NodeKind::TupleLit => {
                let elems_ids = self.slot_children(nid, EdgeSlot::Elem);
                if (n.flags & 1) == 0 && elems_ids.is_empty() {
                    ExprKind::Unit
                } else {
                    let mut elems = Vec::new();
                    for eid in elems_ids {
                        elems.push(self.reconstruct_expr(eid)?);
                    }
                    ExprKind::Tuple(elems)
                }
            }
            NodeKind::ArrayLit => {
                let mut elems = Vec::new();
                for eid in self.slot_children(nid, EdgeSlot::Elem) {
                    elems.push(self.reconstruct_expr(eid)?);
                }
                ExprKind::Array(elems)
            }
            NodeKind::Block => ExprKind::Block(self.reconstruct_block(nid)?),
            NodeKind::Region => {
                let name = self.node_name(n)?;
                let name_span = match self.ir.regions.get(n.region_id as usize) {
                    Some(gr) => self.span(gr.span_id)?,
                    None => span,
                };
                let bid = self.single_child(nid, EdgeSlot::Body)?;
                let body = self.reconstruct_block(bid)?;
                ExprKind::Region {
                    name,
                    name_span,
                    body,
                }
            }
            NodeKind::Alloc => {
                let in_region = match n.op_or_name_str {
                    Some(s) => Some(self.str_at(s)?.to_string()),
                    None => None,
                };
                let tr = self.single_child(nid, EdgeSlot::TypeRef)?;
                let ty = self.reconstruct_type_ref(tr)?;
                let sz = self.single_child(nid, EdgeSlot::Arg)?;
                let size = self.reconstruct_expr(sz)?;
                ExprKind::Alloc {
                    ty,
                    size: Box::new(size),
                    in_region,
                }
            }
            NodeKind::QRegNew => {
                let tr = self.single_child(nid, EdgeSlot::TypeRef)?;
                let ty = self.reconstruct_type_ref(tr)?;
                match ty.base {
                    BaseType::QReg { dim } => ExprKind::QRegNew { dim },
                    _ => return Err(GraphError::InvalidGraph("QRegNew expected QReg type".into())),
                }
            }
            NodeKind::TensorNew => {
                let tr = self.single_child(nid, EdgeSlot::TypeRef)?;
                let ty = self.reconstruct_type_ref(tr)?;
                let (elem_ty, dims) = match ty.base {
                    BaseType::Tensor { elem, dims } => (*elem, dims),
                    _ => {
                        return Err(GraphError::InvalidGraph(
                            "TensorNew expected Tensor type".into(),
                        ))
                    }
                };
                let mut args = Vec::new();
                for aid in self.slot_children(nid, EdgeSlot::Arg) {
                    args.push(self.reconstruct_arg(aid)?);
                }
                ExprKind::TensorNew {
                    elem_ty,
                    dims,
                    args,
                }
            }
            NodeKind::MpsNew => {
                let tr = self.single_child(nid, EdgeSlot::TypeRef)?;
                let ty = self.reconstruct_type_ref(tr)?;
                let (elem_ty, length, chi) = match ty.base {
                    BaseType::Mps { elem, length, chi } => (*elem, length, chi),
                    _ => return Err(GraphError::InvalidGraph("MpsNew expected Mps type".into())),
                };
                let mut args = Vec::new();
                for aid in self.slot_children(nid, EdgeSlot::Arg) {
                    args.push(self.reconstruct_arg(aid)?);
                }
                ExprKind::MpsNew {
                    elem_ty,
                    length,
                    chi,
                    args,
                }
            }
            NodeKind::TensorContract => {
                let out_indices = match n.aux_str {
                    Some(s) => {
                        let txt = self.str_at(s)?;
                        if txt.is_empty() {
                            Vec::new()
                        } else {
                            txt.split(',').map(ToString::to_string).collect()
                        }
                    }
                    None => Vec::new(),
                };
                let mut terms = Vec::new();
                for tid in self.slot_children(nid, EdgeSlot::Term) {
                    let tn = self.node(tid)?;
                    let tspan = self.span(tn.span_id)?;
                    let tensor = self.node_name(tn)?;
                    let indices = match tn.aux_str {
                        Some(s) => self
                            .str_at(s)?
                            .split(',')
                            .map(ToString::to_string)
                            .collect(),
                        None => Vec::new(),
                    };
                    terms.push(ContractTerm {
                        id: NodeId(tid),
                        span: tspan,
                        tensor,
                        indices,
                    });
                }
                ExprKind::TensorContract { terms, out_indices }
            }
            NodeKind::UnaryOp => {
                let ops = self.node_name(n)?;
                let op = UnaryOp::from_str(&ops)
                    .ok_or_else(|| GraphError::InvalidGraph(format!("bad unary op {ops}")))?;
                let inner_id = self.single_child(nid, EdgeSlot::Lhs)?;
                let expr = self.reconstruct_expr(inner_id)?;
                ExprKind::Unary {
                    op,
                    expr: Box::new(expr),
                }
            }
            NodeKind::BinaryOp => {
                let ops = self.node_name(n)?;
                let op = BinOp::from_str(&ops)
                    .ok_or_else(|| GraphError::InvalidGraph(format!("bad bin op {ops}")))?;
                let l = self.single_child(nid, EdgeSlot::Lhs)?;
                let r = self.single_child(nid, EdgeSlot::Rhs)?;
                ExprKind::Binary {
                    op,
                    lhs: Box::new(self.reconstruct_expr(l)?),
                    rhs: Box::new(self.reconstruct_expr(r)?),
                }
            }
            NodeKind::Range => {
                let inclusive = (n.flags & 1) != 0;
                let l = self.single_child(nid, EdgeSlot::Lhs)?;
                let r = self.single_child(nid, EdgeSlot::Rhs)?;
                ExprKind::Range {
                    inclusive,
                    start: Box::new(self.reconstruct_expr(l)?),
                    end: Box::new(self.reconstruct_expr(r)?),
                }
            }
            NodeKind::Cast => {
                let l = self.single_child(nid, EdgeSlot::Lhs)?;
                let expr = self.reconstruct_expr(l)?;
                let tr = self.single_child(nid, EdgeSlot::TypeRef)?;
                let is_paren = (n.flags & 1) != 0;
                let ty = if is_paren {
                    CastType::Paren(Box::new(self.reconstruct_type_ref(tr)?))
                } else {
                    self.reconstruct_cast_type(tr)?
                };
                ExprKind::Cast {
                    expr: Box::new(expr),
                    ty,
                }
            }
            NodeKind::FieldAccess => {
                let field = self.node_name(n)?;
                let t = self.single_child(nid, EdgeSlot::Target)?;
                ExprKind::FieldAccess {
                    target: Box::new(self.reconstruct_expr(t)?),
                    field,
                }
            }
            NodeKind::Index => {
                let t = self.single_child(nid, EdgeSlot::Target)?;
                let mut indices = Vec::new();
                for iid in self.slot_children(nid, EdgeSlot::Index) {
                    indices.push(self.reconstruct_expr(iid)?);
                }
                ExprKind::Index {
                    target: Box::new(self.reconstruct_expr(t)?),
                    indices,
                }
            }
            NodeKind::Call => {
                let t = self.single_child(nid, EdgeSlot::Target)?;
                let mut args = Vec::new();
                for aid in self.slot_children(nid, EdgeSlot::Arg) {
                    args.push(self.reconstruct_arg(aid)?);
                }
                let in_region = n
                    .aux_str
                    .map(|s| self.str_at(s).map(str::to_string))
                    .transpose()?;
                ExprKind::Call {
                    callee: Box::new(self.reconstruct_expr(t)?),
                    args,
                    in_region,
                }
            }
            NodeKind::If => {
                let mut chain: Vec<(u32, Span, Expr, Block)> = Vec::new();
                let mut cur_nid = nid;
                let mut final_else: Option<ElseBranch> = None;
                loop {
                    let cn = self.node(cur_nid)?;
                    let cspan = self.span(cn.span_id)?;
                    let c = self.single_child(cur_nid, EdgeSlot::Cond)?;
                    let tb = self.single_child(cur_nid, EdgeSlot::ThenBranch)?;
                    let cond_e = self.reconstruct_expr(c)?;
                    let then_b = self.reconstruct_block(tb)?;
                    chain.push((cur_nid, cspan, cond_e, then_b));
                    match self.opt_child(cur_nid, EdgeSlot::ElseBranch) {
                        Some(eb) => {
                            let en = self.node(eb)?;
                            if en.kind == NodeKind::Block {
                                final_else = Some(ElseBranch::Block(self.reconstruct_block(eb)?));
                                break;
                            } else if en.kind == NodeKind::If {
                                cur_nid = eb;
                            } else {
                                final_else = Some(ElseBranch::If(Box::new(self.reconstruct_expr(eb)?)));
                                break;
                            }
                        }
                        None => break,
                    }
                }
                let mut acc_else = final_else;
                while chain.len() > 1 {
                    let (id, sp, cond_e, then_b) = chain.pop().unwrap();
                    let nested = Expr {
                        id: NodeId(id),
                        span: sp,
                        kind: ExprKind::If {
                            cond: Box::new(cond_e),
                            then_block: then_b,
                            else_branch: acc_else,
                        },
                    };
                    acc_else = Some(ElseBranch::If(Box::new(nested)));
                }
                let (_id, _sp, cond_e, then_b) = chain.pop().unwrap();
                ExprKind::If {
                    cond: Box::new(cond_e),
                    then_block: then_b,
                    else_branch: acc_else,
                }
            }
            NodeKind::Match => {
                let sc = self.single_child(nid, EdgeSlot::Scrutinee)?;
                let mut arms = Vec::new();
                for aid in self.slot_children(nid, EdgeSlot::Arm) {
                    let an = self.node(aid)?;
                    let aspan = self.span(an.span_id)?;
                    let pid = self.single_child(aid, EdgeSlot::Pattern)?;
                    let bid = self.single_child(aid, EdgeSlot::Body)?;
                    arms.push(MatchArm {
                        id: NodeId(aid),
                        span: aspan,
                        pattern: self.reconstruct_pattern(pid)?,
                        body: self.reconstruct_expr(bid)?,
                    });
                }
                ExprKind::Match {
                    scrutinee: Box::new(self.reconstruct_expr(sc)?),
                    arms,
                }
            }
            NodeKind::ParReduce => {
                let ops = self.node_name(n)?;
                let op = ReduceOp::from_str(&ops);
                let init_id = self.single_child(nid, EdgeSlot::Init)?;
                let vid = self.single_child(nid, EdgeSlot::IterVar)?;
                let vn = self.node(vid)?;
                let var = self.node_name(vn)?;
                let var_span = self.span(vn.span_id)?;
                let iid = self.single_child(nid, EdgeSlot::IterRange)?;
                let bid = self.single_child(nid, EdgeSlot::Body)?;
                ExprKind::ParReduce {
                    op,
                    init: Box::new(self.reconstruct_expr(init_id)?),
                    var_id: NodeId(vid),
                    var,
                    var_span,
                    iter: Box::new(self.reconstruct_expr(iid)?),
                    body: self.reconstruct_block(bid)?,
                }
            }
            NodeKind::Closure => {
                let zero_arg_or_or = (n.flags & 1) != 0;
                let mut params = Vec::new();
                for pid in self.slot_children(nid, EdgeSlot::Param) {
                    let pn = self.node(pid)?;
                    params.push(ClosureParam {
                        id: NodeId(pid),
                        name: self.node_name(pn)?,
                        span: self.span(pn.span_id)?,
                    });
                }
                let bid = self.single_child(nid, EdgeSlot::Body)?;
                ExprKind::Closure {
                    zero_arg_or_or,
                    params,
                    body: Box::new(self.reconstruct_expr(bid)?),
                }
            }
            other => {
                return Err(GraphError::InvalidGraph(format!(
                    "unexpected expr node kind {other:?}"
                )))
            }
        };
        Ok(Expr {
            id: NodeId(nid),
            span,
            kind,
        })
    }
}

// ============================================================================
// Binary `.phir` Wire Format (40B Header, 40B Nodes, 16B Edges, EOF CRC-32C)
// ============================================================================

const PHIR_MAGIC: &[u8; 4] = b"PHIR";
const PHIR_VERSION: u16 = 1;
const NONE_U32: u32 = 0xFFFF_FFFF;
const NONE_U16: u16 = 0xFFFF;
const FLAG_SUBSPAN: u32 = 1 << 16;

pub fn crc32c(data: &[u8]) -> u32 {
    const POLY: u32 = 0x82F6_3B78;
    let mut crc = !0u32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (POLY & mask);
        }
    }
    !crc
}

pub fn encode_binary(ir: &GraphIr) -> Result<Vec<u8>, GraphError> {
    let mut strings = ir.strings.clone();
    let module_str_id = if let Some(idx) = strings.iter().position(|s| s == &ir.module) {
        idx as u32
    } else {
        let idx = strings.len() as u32;
        strings.push(ir.module.clone());
        idx
    };

    let mut buf = Vec::with_capacity(
        40 + ir.spans.len() * 20
            + ir.regions.len() * 12
            + ir.nodes.len() * 40
            + ir.edges.len() * 16
            + ir.roots.len() * 4
            + 4,
    );

    // 40-byte Header
    buf.extend_from_slice(PHIR_MAGIC);
    buf.extend_from_slice(&PHIR_VERSION.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // bit 0: canonical_topo_sorted = 1
    buf.extend_from_slice(&module_str_id.to_le_bytes());
    buf.extend_from_slice(&(strings.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(ir.spans.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(ir.regions.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(ir.types.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(ir.nodes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(ir.edges.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(ir.roots.len() as u32).to_le_bytes());
    debug_assert_eq!(buf.len(), 40);

    // 1. String Table
    for s in &strings {
        let b = s.as_bytes();
        buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
        buf.extend_from_slice(b);
    }

    // 2. Source Span Table (20B/entry)
    for sp in &ir.spans {
        buf.extend_from_slice(&sp.file_str.to_le_bytes());
        buf.extend_from_slice(&sp.start_byte.to_le_bytes());
        buf.extend_from_slice(&sp.end_byte.to_le_bytes());
        buf.extend_from_slice(&sp.line.to_le_bytes());
        buf.extend_from_slice(&sp.col.to_le_bytes());
    }

    // 3. Region Table (12B/entry)
    for r in &ir.regions {
        buf.extend_from_slice(&r.name_str.to_le_bytes());
        buf.extend_from_slice(&r.parent_region.unwrap_or(NONE_U32).to_le_bytes());
        buf.extend_from_slice(&r.span_id.to_le_bytes());
    }

    // 4. Type & Mode Table
    for t in &ir.types {
        buf.push(t.mode as u8);
        buf.push(t.kind as u8);
        buf.extend_from_slice(&t.region_id.unwrap_or(NONE_U32).to_le_bytes());
        buf.extend_from_slice(&t.name_str.unwrap_or(NONE_U32).to_le_bytes());
        buf.extend_from_slice(&t.bit_width.unwrap_or(NONE_U16).to_le_bytes());
        buf.extend_from_slice(&t.elem_type.unwrap_or(NONE_U32).to_le_bytes());
        buf.extend_from_slice(&(t.param_types.len() as u16).to_le_bytes());
        for &pt in &t.param_types {
            buf.extend_from_slice(&pt.to_le_bytes());
        }
        buf.extend_from_slice(&(t.dim_nodes.len() as u16).to_le_bytes());
        for &dn in &t.dim_nodes {
            buf.extend_from_slice(&dn.to_le_bytes());
        }
    }

    // 5. Topological Node Table (exact 40B/entry)
    for n in &ir.nodes {
        buf.push(n.kind as u8);
        buf.push(n.linearity_mask);
        buf.extend_from_slice(&n.effect_mask.to_le_bytes());
        buf.extend_from_slice(&n.flags.to_le_bytes());
        buf.extend_from_slice(&n.type_id.to_le_bytes());
        buf.extend_from_slice(&n.region_id.to_le_bytes());
        buf.extend_from_slice(&n.span_id.to_le_bytes());
        buf.extend_from_slice(&n.op_or_name_str.unwrap_or(NONE_U32).to_le_bytes());
        buf.extend_from_slice(&n.aux_str.unwrap_or(NONE_U32).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // _reserved: u32
        let imm_val = if let Some(u) = n.imm_u64 {
            u
        } else if let Some(i) = n.imm_i64 {
            i as u64
        } else if let Some(f) = n.imm_f64 {
            f.to_bits()
        } else {
            0u64
        };
        buf.extend_from_slice(&imm_val.to_le_bytes());
    }

    // 6. Typed Edge Table (exact 16B/entry, sorted by (src, order, kind, slot_id))
    let mut sorted_edges = ir.edges.clone();
    sorted_edges.sort_by_key(|e| (e.src, e.order, e.kind as u8, e.slot as u8, e.dst));
    for e in &sorted_edges {
        buf.extend_from_slice(&e.src.to_le_bytes());
        buf.extend_from_slice(&e.dst.to_le_bytes());
        buf.push(e.kind as u8);
        buf.push(e.slot as u8);
        buf.extend_from_slice(&e.order.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // _reserved: u32
    }

    // 7. Roots & CRC-32C Footer
    for &r in &ir.roots {
        buf.extend_from_slice(&r.to_le_bytes());
    }
    let crc = crc32c(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());
    Ok(buf)
}

pub fn decode_binary(bytes: &[u8]) -> Result<GraphIr, GraphError> {
    if bytes.len() < 44 {
        return Err(GraphError::BinaryFormat("file shorter than 44 bytes".into()));
    }
    let payload_len = bytes.len() - 4;
    let expected_crc = u32::from_le_bytes(bytes[payload_len..].try_into().unwrap());
    let actual_crc = crc32c(&bytes[..payload_len]);
    if expected_crc != actual_crc {
        return Err(GraphError::CrcMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }

    let mut r = BinReader {
        bytes: &bytes[..payload_len],
        pos: 0,
    };

    let magic = r.take(4)?;
    if magic != PHIR_MAGIC {
        return Err(GraphError::BinaryFormat("bad PHIR magic".into()));
    }
    let version = r.u16()? as u32;
    if version != PHIR_VERSION as u32 {
        return Err(GraphError::BinaryFormat(format!(
            "unsupported PHIR version {version}"
        )));
    }
    let _flags = r.u16()?;
    let module_str_id = r.u32()?;
    let num_strings = r.u32()? as usize;
    let num_spans = r.u32()? as usize;
    let num_regions = r.u32()? as usize;
    let num_types = r.u32()? as usize;
    let num_nodes = r.u32()? as usize;
    let num_edges = r.u32()? as usize;
    let num_roots = r.u32()? as usize;

    // Pre-allocation bounds check against remaining payload bytes to prevent OOM on forged headers
    let remaining = payload_len.saturating_sub(40);
    let min_bytes = num_strings
        .saturating_mul(4)
        .saturating_add(num_spans.saturating_mul(20))
        .saturating_add(num_regions.saturating_mul(12))
        .saturating_add(num_types.saturating_mul(20))
        .saturating_add(num_nodes.saturating_mul(40))
        .saturating_add(num_edges.saturating_mul(16))
        .saturating_add(num_roots.saturating_mul(4));
    if min_bytes > remaining {
        return Err(GraphError::BinaryFormat(
            "section counts exceed remaining file size".into(),
        ));
    }

    let mut strings = Vec::with_capacity(num_strings);
    for _ in 0..num_strings {
        let len = r.u32()? as usize;
        let raw = r.take(len)?;
        let s = std::str::from_utf8(raw)
            .map_err(|e| GraphError::BinaryFormat(e.to_string()))?
            .to_string();
        strings.push(s);
    }
    let module = strings
        .get(module_str_id as usize)
        .cloned()
        .ok_or_else(|| GraphError::BinaryFormat("invalid module_str_id".into()))?;

    let mut spans = Vec::with_capacity(num_spans);
    for id in 0..num_spans {
        let file_str = r.u32()?;
        let start_byte = r.u32()?;
        let end_byte = r.u32()?;
        let line = r.u32()?;
        let col = r.u32()?;
        if (file_str as usize) >= strings.len() || line == 0 || col == 0 {
            return Err(GraphError::BinaryFormat(format!("invalid span {id}")));
        }
        spans.push(GraphSpan {
            id: id as u32,
            file_str,
            start_byte,
            end_byte,
            line,
            col,
        });
    }

    let mut regions = Vec::with_capacity(num_regions);
    for id in 0..num_regions {
        let name_str = r.u32()?;
        let pr = r.u32()?;
        let span_id = r.u32()?;
        if (name_str as usize) >= strings.len() || (span_id as usize) >= spans.len() {
            return Err(GraphError::BinaryFormat(format!("invalid region {id} indices")));
        }
        let parent_region = if pr == NONE_U32 {
            None
        } else {
            if (pr as usize) >= num_regions {
                return Err(GraphError::BinaryFormat(format!(
                    "region {id} parent_region {pr} out of bounds"
                )));
            }
            Some(pr)
        };
        regions.push(GraphRegion {
            id: id as u32,
            name_str,
            parent_region,
            span_id,
        });
    }

    let mut types = Vec::with_capacity(num_types);
    for id in 0..num_types {
        let mode = IrMode::from_u8(r.u8()?)?;
        let kind = TypeKind::from_u8(r.u8()?)?;
        let rid = r.u32()?;
        let ns = r.u32()?;
        let bw = r.u16()?;
        let et = r.u32()?;
        let np = r.u16()? as usize;
        if np.saturating_mul(4) > r.bytes.len().saturating_sub(r.pos) {
            return Err(GraphError::BinaryFormat("type param_types exceed EOF".into()));
        }
        let mut param_types = Vec::with_capacity(np);
        for _ in 0..np {
            let pt = r.u32()?;
            if (pt as usize) >= num_types {
                return Err(GraphError::BinaryFormat(format!(
                    "type {id} param_type {pt} out of bounds"
                )));
            }
            param_types.push(pt);
        }
        let nd = r.u16()? as usize;
        if nd.saturating_mul(4) > r.bytes.len().saturating_sub(r.pos) {
            return Err(GraphError::BinaryFormat("type dim_nodes exceed EOF".into()));
        }
        let mut dim_nodes = Vec::with_capacity(nd);
        for _ in 0..nd {
            let dn = r.u32()?;
            if (dn as usize) >= num_nodes {
                return Err(GraphError::BinaryFormat(format!(
                    "type {id} dim_node {dn} out of bounds"
                )));
            }
            dim_nodes.push(dn);
        }
        let region_id = if rid == NONE_U32 {
            None
        } else {
            if (rid as usize) >= regions.len() {
                return Err(GraphError::BinaryFormat(format!(
                    "type {id} region_id {rid} out of bounds"
                )));
            }
            Some(rid)
        };
        let name_str = if ns == NONE_U32 {
            None
        } else {
            if (ns as usize) >= strings.len() {
                return Err(GraphError::BinaryFormat(format!(
                    "type {id} name_str {ns} out of bounds"
                )));
            }
            Some(ns)
        };
        let elem_type = if et == NONE_U32 {
            None
        } else {
            if (et as usize) >= num_types {
                return Err(GraphError::BinaryFormat(format!(
                    "type {id} elem_type {et} out of bounds"
                )));
            }
            Some(et)
        };
        types.push(GraphType {
            id: id as u32,
            mode,
            kind,
            region_id,
            name_str,
            bit_width: if bw == NONE_U16 { None } else { Some(bw) },
            elem_type,
            param_types,
            dim_nodes,
        });
    }

    let mut nodes = Vec::with_capacity(num_nodes);
    for id in 0..num_nodes {
        let kind = NodeKind::from_u8(r.u8()?)?;
        let linearity_mask = r.u8()?;
        let effect_mask = r.u16()?;
        let flags = r.u32()?;
        let type_id = r.u32()?;
        let region_id = r.u32()?;
        let span_id = r.u32()?;
        let op = r.u32()?;
        let aux = r.u32()?;
        let _reserved = r.u32()?;
        let imm_val = r.u64()?;

        if (type_id as usize) >= types.len()
            || (region_id as usize) >= regions.len()
            || (span_id as usize) >= spans.len()
            || (op != NONE_U32 && (op as usize) >= strings.len())
            || (aux != NONE_U32 && (aux as usize) >= strings.len())
        {
            return Err(GraphError::BinaryFormat(format!("node {id} index out of bounds")));
        }

        let (imm_i64, imm_u64, imm_f64) = if (flags & FLAG_SUBSPAN) != 0
            && matches!(
                kind,
                NodeKind::FnDecl | NodeKind::QKernelDecl | NodeKind::Use | NodeKind::Pattern
            ) {
            if (imm_val as usize) >= spans.len() {
                return Err(GraphError::BinaryFormat(format!(
                    "node {id} subspan {imm_val} out of bounds"
                )));
            }
            (None, Some(imm_val), None)
        } else {
            match kind {
                NodeKind::Literal => match flags & 0x7 {
                    0 => (Some(imm_val as i64), None, None),
                    1 | 5 => (None, Some(imm_val), None),
                    2 => (None, None, Some(f64::from_bits(imm_val))),
                    _ => (None, None, None),
                },
                NodeKind::Pattern => match flags & 0x7 {
                    4 | 6 => (None, Some(imm_val), None),
                    _ => (None, None, None),
                },
                _ => (None, None, None),
            }
        };

        nodes.push(GraphNode {
            id: id as u32,
            kind,
            type_id,
            region_id,
            linearity_mask,
            effect_mask,
            span_id,
            op_or_name_str: if op == NONE_U32 { None } else { Some(op) },
            aux_str: if aux == NONE_U32 { None } else { Some(aux) },
            imm_i64,
            imm_u64,
            imm_f64,
            flags,
        });
    }

    let mut edges = Vec::with_capacity(num_edges);
    for eid in 0..num_edges {
        let src = r.u32()?;
        let dst = r.u32()?;
        let kind = EdgeKind::from_u8(r.u8()?)?;
        let slot = EdgeSlot::from_u8(r.u8()?)?;
        let order = r.u16()?;
        let _reserved = r.u32()?;
        if (src as usize) >= nodes.len() || (dst as usize) >= nodes.len() {
            return Err(GraphError::BinaryFormat(format!(
                "edge {eid} endpoint ({src} -> {dst}) out of bounds"
            )));
        }
        edges.push(GraphEdge {
            src,
            dst,
            kind,
            slot,
            order,
        });
    }

    let mut roots = Vec::with_capacity(num_roots);
    for &root_idx in &[0usize] {
        let _ = root_idx;
    }
    for _ in 0..num_roots {
        let root = r.u32()?;
        if (root as usize) >= nodes.len() {
            return Err(GraphError::BinaryFormat(format!(
                "root {root} out of bounds"
            )));
        }
        roots.push(root);
    }

    if r.pos != r.bytes.len() {
        return Err(GraphError::BinaryFormat("trailing bytes in .phir".into()));
    }

    Ok(GraphIr {
        version,
        module,
        strings,
        spans,
        regions,
        types,
        nodes,
        edges,
        roots,
    })
}

struct BinReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], GraphError> {
        if self.pos + n > self.bytes.len() {
            return Err(GraphError::BinaryFormat("unexpected EOF".into()));
        }
        let s = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, GraphError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, GraphError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, GraphError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, GraphError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use phase_hir::check_program;
    use phase_lexer::tokenize;
    use phase_parser::parse_program;

    #[test]
    fn test_roundtrip_all_five_examples_ast_json_and_binary() {
        let files = [
            (
                "01_parallel_reduce",
                include_str!("../../../examples/side_by_side/01_parallel_reduce/phase.ph"),
            ),
            (
                "02_matmul_tile",
                include_str!("../../../examples/side_by_side/02_matmul_tile/phase.ph"),
            ),
            (
                "03_graph_pagerank",
                include_str!("../../../examples/side_by_side/03_graph_pagerank/phase.ph"),
            ),
            (
                "04_mps_autodiff",
                include_str!("../../../examples/side_by_side/04_mps_autodiff/phase.ph"),
            ),
            (
                "05_vqe_hybrid",
                include_str!("../../../examples/side_by_side/05_vqe_hybrid/phase.ph"),
            ),
        ];

        for (name, src) in files {
            let toks = tokenize(0, src).expect("lex");
            let ast = parse_program(&toks).expect("parse");
            let hir = check_program(&ast).expect("hir");

            let ir = ast_to_graph_with_hir(&ast, Some(&hir), name);

            // 1. JSON encode/decode round-trip
            let json = encode_json(&ir).expect("json encode");
            let ir_from_json = decode_json(&json).expect("json decode");
            assert_eq!(ir_from_json, ir, "JSON roundtrip mismatch for {name}");

            // 2. Binary .phir encode/decode round-trip + exact size invariants
            let bin = encode_binary(&ir).expect("bin encode");
            assert_eq!(&bin[0..4], b"PHIR");
            let ir_from_bin = decode_binary(&bin).expect("bin decode");
            assert_eq!(ir_from_bin, ir, "Binary roundtrip mismatch for {name}");

            // 3. Spanning tree check: every non-root node has exactly 1 AstChild incoming edge
            let mut in_deg = vec![0usize; ir.nodes.len()];
            for e in &ir.edges {
                if e.kind == EdgeKind::AstChild {
                    in_deg[e.dst as usize] += 1;
                }
            }
            for (nid, &deg) in in_deg.iter().enumerate() {
                if ir.roots.contains(&(nid as u32)) {
                    assert_eq!(deg, 0, "root has incoming AstChild edge in {name}");
                } else {
                    assert_eq!(
                        deg, 1,
                        "node {nid} ({:?}) in {name} has {deg} AstChild parents",
                        ir.nodes[nid].kind
                    );
                }
            }

            // 4. Lossless AST bijection: graph_to_ast(ast_to_graph(ast)) == ast
            let ast2 = graph_to_ast(&ir_from_bin).expect("reconstruct ast");
            assert_eq!(ast2, ast, "AST bijection mismatch for {name}");
        }
    }

    #[test]
    fn test_roundtrip_all_grammar_constructs() {
        let src = r#"
mod math
use std::io::{read, write}
const PI: f64 = 3.14159
type Vec3 = [f64; 3]
type Alias<T: Dup, @r> = &tensor<T>[4, 4]@r

lin struct QPair {
    pub a: qbit,
    b: qreg<4>,
}

aff enum Msg<T> {
    Empty,
    Data(T, (i32, bool)),
}

extern "C" fn puts(s: *u8) -> i32;
extern "C" {
    fn malloc(n: usize) -> *mut u8;
}

#inline
#tile(32, 32)
pub fn full_test<@r, copy T: Dup>(
    mut x: T,
    cb: fn@r(&f64@r) -> f64,
    arr: [i32; 2],
) in r -> f64
  requires arr[0] >= 0
  ensures true
{
    let mut y: copy i32 = -1 as i32
    let tup = (1, 'z', "ok", true, ())
    let ar = [1, 2, 3]
    let f0 = || y
    let f1 = |a, b| a + b
    let m = mps<f64>[8; 16](0.0)
    let t = tensor<f64>[2, 2](named: 1.0)
    let mut q = qreg<(2 + 2)>()
    par {
        y += 1
    }
    for k in 0..=4 {
        invariant k >= 0
        assert k <= 4
        if k == 2 {
            continue
        }
        if k == 3 {
            break
        }
    }
    while y < 0 {
        y = 0
    }
    unsafe {
        let _p = (x as *u8)
    }
    let res = match y {
        0 => 1.0,
        _ => 2.0,
    }
    return res
}
"#;
        let toks = tokenize(0, src).expect("lex");
        let ast = parse_program(&toks).expect("parse");
        let ir = ast_to_graph(&ast);
        let bin = encode_binary(&ir).expect("bin");
        let ir2 = decode_binary(&bin).expect("decode");
        let ast2 = graph_to_ast(&ir2).expect("reconstruct");
        assert_eq!(ast2, ast);
    }

    #[test]
    fn test_binary_crc_and_record_sizes() {
        let toks = tokenize(0, "fn f(x: i32) -> i32 { x + 1 }").unwrap();
        let ast = parse_program(&toks).unwrap();
        let ir = ast_to_graph(&ast);
        let mut bin = encode_binary(&ir).unwrap();

        // Check CRC mismatch detection
        let last = bin.len() - 1;
        bin[last] ^= 0xFF;
        assert!(matches!(
            decode_binary(&bin),
            Err(GraphError::CrcMismatch { .. })
        ));
        bin[last] ^= 0xFF;
        assert!(decode_binary(&bin).is_ok());

        // Check TypeParam bits1..2 mode encoding
        let toks2 = tokenize(0, "fn g<copy A: Dup, aff B, lin C, D>(a: A) {}").unwrap();
        let ast2 = parse_program(&toks2).unwrap();
        let ir2 = ast_to_graph(&ast2);
        let tps: Vec<&GraphNode> = ir2
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::TypeParam)
            .collect();
        assert_eq!(tps.len(), 4);
        assert_eq!((tps[0].flags >> 1) & 3, 1); // copy
        assert_eq!((tps[1].flags >> 1) & 3, 2); // aff
        assert_eq!((tps[2].flags >> 1) & 3, 3); // lin
        assert_eq!((tps[3].flags >> 1) & 3, 0); // none
        assert_eq!(graph_to_ast(&ir2).unwrap(), ast2);

        // Verify exact binary layout size math:
        // Header (40) + Strings + Spans (20*N) + Regions (12*N) + Types + Nodes (40*N) + Edges (16*N) + Roots (4*N) + CRC (4)
        let str_bytes: usize = ir2.strings.iter().map(|s| 4 + s.len()).sum();
        let type_bytes: usize = ir2
            .types
            .iter()
            .map(|t| 20 + t.param_types.len() * 4 + t.dim_nodes.len() * 4)
            .sum();
        let expected_len = 40
            + str_bytes
            + ir2.spans.len() * 20
            + ir2.regions.len() * 12
            + type_bytes
            + ir2.nodes.len() * 40
            + ir2.edges.len() * 16
            + ir2.roots.len() * 4
            + 4;
        let bin2 = encode_binary(&ir2).unwrap();
        assert_eq!(bin2.len(), expected_len);
    }

    #[test]
    fn test_json_schema_conformance() {
        let schema: serde_json::Value =
            serde_json::from_str(include_str!("../../../schema/graph_ir.schema.json"))
                .expect("valid schema json");
        let root_props = schema["properties"].as_object().unwrap();

        let files = [
            (
                "01_parallel_reduce",
                include_str!("../../../examples/side_by_side/01_parallel_reduce/phase.ph"),
            ),
            (
                "02_matmul_tile",
                include_str!("../../../examples/side_by_side/02_matmul_tile/phase.ph"),
            ),
            (
                "03_graph_pagerank",
                include_str!("../../../examples/side_by_side/03_graph_pagerank/phase.ph"),
            ),
            (
                "04_mps_autodiff",
                include_str!("../../../examples/side_by_side/04_mps_autodiff/phase.ph"),
            ),
            (
                "05_vqe_hybrid",
                include_str!("../../../examples/side_by_side/05_vqe_hybrid/phase.ph"),
            ),
        ];

        for (name, src) in files {
            let toks = tokenize(0, src).unwrap();
            let ast = parse_program(&toks).unwrap();
            let hir = check_program(&ast).unwrap();
            let ir = ast_to_graph_with_hir(&ast, Some(&hir), name);
            let json_str = encode_json(&ir).unwrap();
            let val: serde_json::Value = serde_json::from_str(&json_str).unwrap();
            let obj = val.as_object().unwrap();

            for req in schema["required"].as_array().unwrap() {
                assert!(obj.contains_key(req.as_str().unwrap()), "missing root key {req}");
            }
            for k in obj.keys() {
                assert!(root_props.contains_key(k), "unexpected root key {k}");
            }
            assert_eq!(obj["version"].as_u64(), Some(1));
            assert!(obj["module"].as_str().is_some_and(|s| !s.is_empty()));
            assert!(obj["strings"].as_array().is_some_and(|a| a.iter().all(|v| v.is_string())));
            assert!(obj["roots"].as_array().is_some_and(|a| a.iter().all(|v| v.as_u64().is_some())));

            let validate_prop = |prop_schema: &serde_json::Value, v: &serde_json::Value, ctx: &str| {
                let ty_val = &prop_schema["type"];
                let allowed_types: Vec<&str> = if let Some(s) = ty_val.as_str() {
                    vec![s]
                } else if let Some(arr) = ty_val.as_array() {
                    arr.iter().filter_map(|x| x.as_str()).collect()
                } else {
                    vec![]
                };
                if !allowed_types.is_empty() {
                    let ok = allowed_types.iter().any(|&t| match t {
                        "null" => v.is_null(),
                        "integer" => v.is_i64() || v.is_u64(),
                        "number" => v.is_number(),
                        "string" => v.is_string(),
                        "array" => v.is_array(),
                        "object" => v.is_object(),
                        "boolean" => v.is_boolean(),
                        _ => false,
                    });
                    assert!(ok, "{ctx}: value {v} does not match schema types {allowed_types:?}");
                }
                if !v.is_null() {
                    if let Some(min) = prop_schema.get("minimum").and_then(|m| m.as_u64()) {
                        assert!(v.as_u64().is_some_and(|n| n >= min), "{ctx}: {v} < minimum {min}");
                    }
                    if let Some(max) = prop_schema.get("maximum").and_then(|m| m.as_u64()) {
                        assert!(v.as_u64().is_some_and(|n| n <= max), "{ctx}: {v} > maximum {max}");
                    }
                    if let Some(en) = prop_schema.get("enum").and_then(|e| e.as_array()) {
                        assert!(en.contains(v), "{ctx}: value {v} not in schema enum");
                    }
                    if let Some(arr) = v.as_array() {
                        if let Some(item_min) = prop_schema.get("items").and_then(|i| i.get("minimum")).and_then(|m| m.as_u64()) {
                            for elem in arr {
                                assert!(elem.as_u64().is_some_and(|n| n >= item_min));
                            }
                        }
                    }
                }
            };

            let check_array_items = |arr_name: &str, items: &Vec<serde_json::Value>| {
                let item_schema = &root_props[arr_name]["items"];
                let item_props = item_schema["properties"].as_object().unwrap();
                let item_req = item_schema["required"].as_array().unwrap();
                assert_eq!(item_schema["additionalProperties"].as_bool(), Some(false));
                for item in items {
                    let iobj = item.as_object().unwrap();
                    for r in item_req {
                        assert!(
                            iobj.contains_key(r.as_str().unwrap()),
                            "{arr_name} missing required key {r}"
                        );
                    }
                    for (k, v) in iobj {
                        assert!(
                            item_props.contains_key(k),
                            "{arr_name} has unexpected key {k}"
                        );
                        validate_prop(&item_props[k], v, &format!("{arr_name}.{k}"));
                    }
                }
            };

            check_array_items("spans", obj["spans"].as_array().unwrap());
            check_array_items("regions", obj["regions"].as_array().unwrap());
            check_array_items("types", obj["types"].as_array().unwrap());
            check_array_items("nodes", obj["nodes"].as_array().unwrap());
            check_array_items("edges", obj["edges"].as_array().unwrap());
        }
    }

    #[test]
    fn test_binary_bounds_validation_rejects_corrupt_indices_and_counts() {
        let toks = tokenize(0, "fn f(x: i32) -> i32 { x + 1 }").unwrap();
        let ast = parse_program(&toks).unwrap();
        let ir = ast_to_graph(&ast);

        // 1. Forged huge num_nodes with valid CRC must return Err(BinaryFormat), NOT panic/OOM
        let mut bin = encode_binary(&ir).unwrap();
        let payload_len = bin.len() - 4;
        bin[0x1C..0x20].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        let new_crc = crc32c(&bin[..payload_len]);
        bin[payload_len..].copy_from_slice(&new_crc.to_le_bytes());
        assert!(matches!(decode_binary(&bin), Err(GraphError::BinaryFormat(_))));

        // 2. Out-of-bounds edge dst with valid CRC must return Err(BinaryFormat)
        let mut bad_ir = ir.clone();
        bad_ir.edges[0].dst = 99999;
        let bad_bin = encode_binary(&bad_ir).unwrap();
        assert!(matches!(decode_binary(&bad_bin), Err(GraphError::BinaryFormat(_))));
    }
}
