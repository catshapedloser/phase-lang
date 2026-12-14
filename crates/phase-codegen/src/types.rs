use std::collections::HashMap;

use phase_ast::*;
use phase_hir::HirType;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Target {
    NativeArm64,
    X86_64,
    Wasm32,
    Nvptx64,
}

impl Target {
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "native" | "arm64" | "aarch64" | "arm64-apple-macosx" => Some(Self::NativeArm64),
            "x86_64" | "amd64" | "x86_64-apple-macos11" => Some(Self::X86_64),
            "wasm32" | "wasm" | "wasm32-unknown-unknown" => Some(Self::Wasm32),
            "nvptx64" | "nvptx" | "cuda" | "nvptx64-nvidia-cuda" => Some(Self::Nvptx64),
            _ => None,
        }
    }

    pub fn triple(self) -> &'static str {
        match self {
            Self::NativeArm64 => "arm64-apple-macosx",
            Self::X86_64 => "x86_64-apple-macos11",
            Self::Wasm32 => "wasm32-unknown-unknown",
            Self::Nvptx64 => "nvptx64-nvidia-cuda",
        }
    }

    pub fn datalayout(self) -> &'static str {
        match self {
            Self::NativeArm64 => {
                "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32"
            }
            Self::X86_64 => {
                "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
            }
            Self::Wasm32 => {
                "e-m:e-p:32:32-p10:8:8-p20:8:8-i64:64-i128:128-n32:64-S128-ni:1:10:20"
            }
            Self::Nvptx64 => "e-i64:64-i128:128-v16:16-v32:32-n16:32:64",
        }
    }

    pub fn ptr_bits(self) -> u16 {
        match self {
            Self::Wasm32 => 32,
            Self::NativeArm64 | Self::X86_64 | Self::Nvptx64 => 64,
        }
    }

    pub fn ptr_bytes(self) -> u64 {
        u64::from(self.ptr_bits() / 8)
    }

    pub fn usize_ir_ty(self) -> &'static str {
        match self {
            Self::Wasm32 => "i32",
            Self::NativeArm64 | Self::X86_64 | Self::Nvptx64 => "i64",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValType {
    Void,
    Bool,
    Int(u16),
    UInt(u16),
    Float(u16),
    Bit1,
    Trit2,
    Char,
    Str,
    Ptr { is_mut: bool, inner: Box<ValType> },
    Ref { is_mut: bool, inner: Box<ValType> },
    Slice { is_mut: bool, elem: Box<ValType> },
    Array { elem: Box<ValType>, len: u64 },
    Tuple(Vec<ValType>),
    Struct(String),
    SoaTable(String),
    Enum(String),
    Tensor { elem: Box<ValType>, rank: usize },
    Mps { elem: Box<ValType> },
    QReg(u64),
    QBit,
    Closure {
        params: Vec<ValType>,
        ret: Box<ValType>,
        mode: Mode,
    },
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct StructLayout {
    pub name: String,
    pub is_repr_c: bool,
    pub is_packed: bool,
    pub has_explicit_offsets: bool,
    pub uses_packed_llvm_repr: bool,
    pub mode: Mode,
    pub fields: Vec<(String, ValType)>,
    pub field_abi_strs: Vec<String>,
    pub field_ir_indices: Vec<usize>,
    pub field_offsets: Vec<u64>,
    pub total_size: u64,
    pub total_align: u64,
}

impl StructLayout {
    pub fn field_ir_index(&self, logical_idx: usize) -> usize {
        self.field_ir_indices.get(logical_idx).copied().unwrap_or(logical_idx)
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct EnumLayout {
    pub name: String,
    pub mode: Mode,
    pub variants: Vec<(String, Vec<ValType>)>,
    pub variant_payload_abi_strs: Vec<Vec<String>>,
    pub max_payload_bytes: u64,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SoaTableLayout {
    pub name: String,
    pub mode: Mode,
    /// `(field_name, elem_ty, is_cold)`
    pub fields: Vec<(String, ValType, bool)>,
    pub field_abi_strs: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct TypeCtx {
    pub target: Target,
    pub structs: HashMap<String, StructLayout>,
    pub soa_tables: HashMap<String, SoaTableLayout>,
    pub enums: HashMap<String, EnumLayout>,
    pub generic_structs: HashMap<String, (bool, bool, StructDecl)>,
    pub generic_enums: HashMap<String, EnumDecl>,
    pub aliases: HashMap<String, ValType>,
    pub alias_abi_strs: HashMap<String, String>,
    pub consts_int: HashMap<String, i64>,
    pub pending_type_defs: Vec<String>,
    pub layout_error: Option<String>,
}

impl TypeCtx {
    pub fn new(target: Target) -> Self {
        Self {
            target,
            structs: HashMap::new(),
            soa_tables: HashMap::new(),
            enums: HashMap::new(),
            generic_structs: HashMap::new(),
            generic_enums: HashMap::new(),
            aliases: HashMap::new(),
            alias_abi_strs: HashMap::new(),
            consts_int: HashMap::new(),
            pending_type_defs: Vec::new(),
            layout_error: None,
        }
    }

    pub fn eval_const_int_expr(expr: &Expr, consts_int: &HashMap<String, i64>) -> Option<i64> {
        match &expr.kind {
            ExprKind::Literal(Literal::Int { value, .. }) => i64::try_from(*value).ok(),
            ExprKind::Path(p) => consts_int.get(&p.as_joined()).copied(),
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => Self::eval_const_int_expr(inner, consts_int)?.checked_neg(),
            ExprKind::Binary { op, lhs, rhs } => {
                let l = Self::eval_const_int_expr(lhs, consts_int)?;
                let r = Self::eval_const_int_expr(rhs, consts_int)?;
                match op {
                    BinOp::Add => l.checked_add(r),
                    BinOp::Sub => l.checked_sub(r),
                    BinOp::Mul => l.checked_mul(r),
                    BinOp::Div if r != 0 => l.checked_div(r),
                    BinOp::Rem if r != 0 => l.checked_rem(r),
                    BinOp::BitAnd => Some(l & r),
                    BinOp::BitOr => Some(l | r),
                    BinOp::BitXor => Some(l ^ r),
                    BinOp::Shl => u32::try_from(r).ok().and_then(|s| l.checked_shl(s)),
                    BinOp::Shr => u32::try_from(r).ok().and_then(|s| l.checked_shr(s)),
                    _ => None,
                }
            }
            ExprKind::Cast { expr: inner, ty } => {
                let is_int = match ty {
                    CastType::Path(p) => matches!(
                        p.as_joined().as_str(),
                        "i8" | "i16" | "i32" | "i64" | "isize" | "u8" | "u16" | "u32" | "u64" | "usize"
                    ),
                    CastType::Paren(t) => matches!(
                        &t.base,
                        BaseType::Named { path, type_args }
                            if type_args.is_empty()
                                && matches!(
                                    path.as_joined().as_str(),
                                    "i8" | "i16" | "i32" | "i64" | "isize" | "u8" | "u16" | "u32" | "u64" | "usize"
                                )
                    ),
                    CastType::Ptr { .. } => false,
                };
                if is_int {
                    Self::eval_const_int_expr(inner, consts_int)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub fn eval_const_dim_u64(dim: &ConstDim, consts_int: &HashMap<String, i64>) -> Option<u64> {
        let v = match dim {
            ConstDim::Int { value, .. } => i64::try_from(*value).ok()?,
            ConstDim::Ident { name, .. } => *consts_int.get(name)?,
            ConstDim::Expr(e) => Self::eval_const_int_expr(e, consts_int)?,
        };
        if v >= 1 { Some(v as u64) } else { None }
    }

    pub fn usize_ty(&self) -> ValType {
        ValType::UInt(self.target.ptr_bits())
    }

    pub fn mangle_name(base: &str, args: &[ValType]) -> String {
        if args.is_empty() {
            return base.to_string();
        }
        let parts: Vec<String> = args.iter().map(Self::mangle_ty).collect();
        format!("{base}__{}", parts.join("__"))
    }

    fn mangle_ty(ty: &ValType) -> String {
        match ty {
            ValType::Void => "void".into(),
            ValType::Bool => "bool".into(),
            ValType::Int(w) => format!("i{w}"),
            ValType::UInt(w) => format!("u{w}"),
            ValType::Float(w) => format!("f{w}"),
            ValType::Bit1 => "b1".into(),
            ValType::Trit2 => "t2".into(),
            ValType::Char => "char".into(),
            ValType::Str => "str".into(),
            ValType::Ptr { is_mut, inner } => {
                format!("{}_{}", if *is_mut { "pm" } else { "pc" }, Self::mangle_ty(inner))
            }
            ValType::Ref { is_mut, inner } => {
                format!("{}_{}", if *is_mut { "rm" } else { "rc" }, Self::mangle_ty(inner))
            }
            ValType::Slice { is_mut, elem } => {
                format!("{}_{}", if *is_mut { "sm" } else { "sc" }, Self::mangle_ty(elem))
            }
            ValType::Array { elem, len } => format!("arr{len}_{}", Self::mangle_ty(elem)),
            ValType::Tuple(ts) => {
                let ps: Vec<String> = ts.iter().map(Self::mangle_ty).collect();
                format!("tup_{}", ps.join("_"))
            }
            ValType::Struct(n) | ValType::SoaTable(n) | ValType::Enum(n) => n.clone(),
            ValType::Tensor { elem, rank } => format!("tens{rank}_{}", Self::mangle_ty(elem)),
            ValType::Mps { elem } => format!("mps_{}", Self::mangle_ty(elem)),
            ValType::QReg(n) => format!("qreg{n}"),
            ValType::QBit => "qbit".into(),
            ValType::Closure { .. } => "fn".into(),
        }
    }

    pub fn ty_needs_explicit_padding(&self, ty: &ValType) -> bool {
        match ty {
            ValType::Struct(name) => self
                .structs
                .get(name)
                .is_some_and(|st| st.uses_packed_llvm_repr && st.total_align > 1),
            ValType::Array { elem, .. } => self.ty_needs_explicit_padding(elem),
            ValType::Tuple(ts) => ts.iter().any(|t| self.ty_needs_explicit_padding(t)),
            _ => false,
        }
    }

    pub fn ty_is_packed_layout(&self, ty: &ValType) -> bool {
        match ty {
            ValType::Struct(name) => self
                .structs
                .get(name)
                .is_some_and(|st| st.is_packed || st.has_explicit_offsets),
            ValType::Array { elem, .. } => self.ty_is_packed_layout(elem),
            ValType::Tuple(ts) => ts.iter().any(|t| self.ty_is_packed_layout(t)),
            _ => false,
        }
    }

    pub fn build_struct_layout_and_ir_def(
        &self,
        name: String,
        is_repr_c: bool,
        is_packed: bool,
        mode: Mode,
        fields: Vec<(String, ValType)>,
        field_abi_strs: Vec<String>,
        explicit_offsets: &[Option<u64>],
    ) -> Result<(StructLayout, String), String> {
        const MAX_STRUCT_BYTES: u64 = 256u64 * 1024 * 1024;
        let has_explicit_offsets = explicit_offsets.iter().any(|o| o.is_some());
        let child_needs_explicit = fields
            .iter()
            .any(|(_, ft)| self.ty_needs_explicit_padding(ft));
        if !is_packed && !has_explicit_offsets && !child_needs_explicit {
            let mut off = 0u64;
            let mut max_align = 1u64;
            let mut field_offsets = Vec::with_capacity(fields.len());
            let mut field_ir_indices = Vec::with_capacity(fields.len());
            let mut ir_elems = Vec::with_capacity(fields.len());
            for (i, (fname, ft)) in fields.iter().enumerate() {
                let (sz, al) = self.size_and_align(ft);
                max_align = max_align.max(al);
                off = checked_align_up(off, al)
                    .ok_or_else(|| format!("struct `{name}` field `{fname}` alignment overflow"))?;
                field_offsets.push(off);
                field_ir_indices.push(i);
                ir_elems.push(self.ir_mem_ty(ft));
                off = off
                    .checked_add(sz)
                    .ok_or_else(|| format!("struct `{name}` field `{fname}` size overflow"))?;
            }
            let total_size = if fields.is_empty() {
                1
            } else {
                checked_align_up(off, max_align)
                    .ok_or_else(|| format!("struct `{name}` total size overflow"))?
            };
            let body = if ir_elems.is_empty() {
                "i8".to_string()
            } else {
                ir_elems.join(", ")
            };
            let def = format!("%struct.{name} = type {{ {body} }}");
            let layout = StructLayout {
                name,
                is_repr_c,
                is_packed: false,
                has_explicit_offsets: false,
                uses_packed_llvm_repr: false,
                mode,
                fields,
                field_abi_strs,
                field_ir_indices,
                field_offsets,
                total_size,
                total_align: max_align,
            };
            return Ok((layout, def));
        }

        let mut off = 0u64;
        let mut max_align = 1u64;
        let mut field_offsets = Vec::with_capacity(fields.len());
        let mut field_ir_indices = Vec::with_capacity(fields.len());
        let mut ir_elems: Vec<String> = Vec::new();
        for (i, (fname, ft)) in fields.iter().enumerate() {
            let (sz, al) = self.size_and_align(ft);
            let target_off = if let Some(Some(exp)) = explicit_offsets.get(i) {
                if *exp > (i64::MAX as u64) || *exp > MAX_STRUCT_BYTES {
                    return Err(format!(
                        "struct `{name}` field `{fname}` #offset({exp}) exceeds maximum struct byte offset (256 MiB)"
                    ));
                }
                if *exp < off {
                    return Err(format!(
                        "struct `{name}` field `{fname}` #offset({exp}) overlaps previous field ending at byte {off}"
                    ));
                }
                *exp
            } else if is_packed {
                off
            } else {
                checked_align_up(off, al)
                    .ok_or_else(|| format!("struct `{name}` field `{fname}` alignment overflow"))?
            };
            if target_off > off {
                ir_elems.push(format!("[{} x i8]", target_off - off));
                off = target_off;
            }
            if !is_packed {
                max_align = max_align.max(al);
            }
            field_offsets.push(off);
            field_ir_indices.push(ir_elems.len());
            ir_elems.push(self.ir_mem_ty(ft));
            off = off
                .checked_add(sz)
                .filter(|&v| v <= (i64::MAX as u64) && (!has_explicit_offsets || v <= MAX_STRUCT_BYTES))
                .ok_or_else(|| format!("struct `{name}` field `{fname}` size overflows maximum struct size"))?;
        }
        let total_align = if is_packed { 1 } else { max_align };
        let final_size = if fields.is_empty() {
            1
        } else {
            checked_align_up(off, total_align)
                .filter(|&v| v <= (i64::MAX as u64) && (!has_explicit_offsets || v <= MAX_STRUCT_BYTES))
                .ok_or_else(|| format!("struct `{name}` total size exceeds maximum struct size"))?
        };
        if !fields.is_empty() && final_size > off {
            ir_elems.push(format!("[{} x i8]", final_size - off));
        }
        let body = if ir_elems.is_empty() {
            "i8".to_string()
        } else {
            ir_elems.join(", ")
        };
        let def = format!("%struct.{name} = type <{{ {body} }}>");
        let layout = StructLayout {
            name,
            is_repr_c,
            is_packed,
            has_explicit_offsets,
            uses_packed_llvm_repr: true,
            mode,
            fields,
            field_abi_strs,
            field_ir_indices,
            field_offsets,
            total_size: final_size,
            total_align,
        };
        Ok((layout, def))
    }

    pub fn extract_field_offset_attr(f: &FieldDecl) -> Option<u64> {
        for a in &f.attrs {
            if a.name == "offset" {
                if let Some(arg) = a.args.first() {
                    if let ExprKind::Literal(Literal::Int { value, .. }) = &arg.value.kind {
                        return Some(*value);
                    }
                }
            }
        }
        None
    }

    pub fn monomorphize_struct(&mut self, base: &str, type_args: &[ValType]) -> Option<String> {
        if let Some((is_repr_c, is_packed, decl)) = self.generic_structs.get(base).cloned() {
            let mangled = Self::mangle_name(base, type_args);
            if self.structs.contains_key(&mangled) {
                return Some(mangled);
            }
            let mut subst = HashMap::new();
            let mut idx = 0usize;
            for tp in &decl.type_params {
                if let TypeParamKind::Type { name, .. } = &tp.kind {
                    if let Some(arg_ty) = type_args.get(idx) {
                        subst.insert(name.clone(), arg_ty.clone());
                    }
                    idx += 1;
                }
            }
            let mut fields = Vec::with_capacity(decl.fields.len());
            let mut field_abi_strs = Vec::with_capacity(decl.fields.len());
            let mut explicit_offsets = Vec::with_capacity(decl.fields.len());
            for f in &decl.fields {
                let ft = self.from_type_expr_subst(&f.ty, &subst);
                let abi_s = self.abi_type_str_for_type_expr(&f.ty, &subst);
                fields.push((f.name.clone(), ft));
                field_abi_strs.push(abi_s);
                explicit_offsets.push(Self::extract_field_offset_attr(f));
            }
            let (layout, def) = match self.build_struct_layout_and_ir_def(
                mangled.clone(),
                is_repr_c,
                is_packed,
                decl.mode.unwrap_or(Mode::Aff),
                fields,
                field_abi_strs,
                &explicit_offsets,
            ) {
                Ok(pair) => pair,
                Err(e) => {
                    if self.layout_error.is_none() {
                        self.layout_error = Some(e);
                    }
                    return None;
                }
            };
            self.pending_type_defs.push(def);
            self.structs.insert(mangled.clone(), layout);
            Some(mangled)
        } else {
            None
        }
    }

    pub fn monomorphize_enum(&mut self, base: &str, type_args: &[ValType]) -> Option<String> {
        if let Some(decl) = self.generic_enums.get(base).cloned() {
            let mangled = Self::mangle_name(base, type_args);
            if self.enums.contains_key(&mangled) {
                return Some(mangled);
            }
            let mut subst = HashMap::new();
            let mut idx = 0usize;
            for tp in &decl.type_params {
                if let TypeParamKind::Type { name, .. } = &tp.kind {
                    if let Some(arg_ty) = type_args.get(idx) {
                        subst.insert(name.clone(), arg_ty.clone());
                    }
                    idx += 1;
                }
            }
            let mut variants = Vec::new();
            let mut variant_payload_abi_strs = Vec::new();
            let mut max_payload = 0u64;
            for v in &decl.variants {
                let pts: Vec<ValType> = v
                    .payload
                    .iter()
                    .map(|p| self.from_type_expr_subst(p, &subst))
                    .collect();
                let pabis: Vec<String> = v
                    .payload
                    .iter()
                    .map(|p| self.abi_type_str_for_type_expr(p, &subst))
                    .collect();
                let mut off = 0u64;
                for pt in &pts {
                    let (sz, al) = self.size_and_align(pt);
                    off = align_up(off, al) + sz;
                }
                max_payload = max_payload.max(off);
                variants.push((v.name.clone(), pts));
                variant_payload_abi_strs.push(pabis);
            }
            if max_payload == 0 {
                self.pending_type_defs
                    .push(format!("%enum.{mangled} = type {{ i32 }}"));
            } else {
                let n_i64 = max_payload.div_ceil(8).max(1);
                self.pending_type_defs
                    .push(format!("%enum.{mangled} = type {{ i32, i32, [{n_i64} x i64] }}"));
            }
            self.enums.insert(
                mangled.clone(),
                EnumLayout {
                    name: mangled.clone(),
                    mode: decl.mode.unwrap_or(Mode::Aff),
                    variants,
                    variant_payload_abi_strs,
                    max_payload_bytes: max_payload,
                },
            );
            Some(mangled)
        } else {
            None
        }
    }

    pub fn ir_ty(&self, ty: &ValType) -> String {
        match ty {
            ValType::Void => "void".to_string(),
            ValType::Bool => "i1".to_string(),
            ValType::Int(w) | ValType::UInt(w) => format!("i{w}"),
            ValType::Float(16) => "half".to_string(),
            ValType::Float(32) => "float".to_string(),
            ValType::Float(_) => "double".to_string(),
            ValType::Bit1 | ValType::Trit2 => "i8".to_string(),
            ValType::Char => "i32".to_string(),
            ValType::Str => format!("{{ ptr, {} }}", self.target.usize_ir_ty()),
            ValType::Ptr { .. } => "ptr".to_string(),
            ValType::Ref { .. } => "ptr".to_string(),
            ValType::Slice { .. } => format!("{{ ptr, {} }}", self.target.usize_ir_ty()),
            ValType::Array { elem, len } => format!("[{len} x {}]", self.ir_mem_ty(elem)),
            ValType::Tuple(ts) => {
                if ts.is_empty() {
                    "i8".to_string()
                } else {
                    let parts: Vec<String> = ts.iter().map(|t| self.ir_mem_ty(t)).collect();
                    format!("{{ {} }}", parts.join(", "))
                }
            }
            ValType::Struct(name) => format!("%struct.{name}"),
            ValType::SoaTable(name) => format!("%soa.{name}"),
            ValType::Enum(name) => format!("%enum.{name}"),
            ValType::Tensor { rank, .. } => {
                let uty = self.target.usize_ir_ty();
                let r = (*rank).max(1);
                format!("{{ ptr, {uty}, [{r} x {uty}], i1 }}")
            }
            ValType::Mps { .. } => "ptr".to_string(),
            ValType::QReg(_) => "ptr".to_string(),
            ValType::QBit => "{ ptr, i32 }".to_string(),
            ValType::Closure { .. } => {
                let uty = self.target.usize_ir_ty();
                let words = if uty == "i32" { "[16 x i32]" } else { "[8 x i64]" };
                format!("{{ ptr, ptr, {words} }}")
            }
        }
    }

    /// Type used inside aggregates/memory (same as ir_ty except Void -> i8).
    pub fn ir_mem_ty(&self, ty: &ValType) -> String {
        match ty {
            ValType::Void => "i8".to_string(),
            other => self.ir_ty(other),
        }
    }

    pub fn size_and_align(&self, ty: &ValType) -> (u64, u64) {
        let ptr_sz = self.target.ptr_bytes();
        match ty {
            ValType::Void | ValType::Bool | ValType::Bit1 | ValType::Trit2 => (1, 1),
            ValType::Int(w) | ValType::UInt(w) | ValType::Float(w) => {
                let bytes = (u64::from(*w) / 8).max(1);
                (bytes, bytes.min(8))
            }
            ValType::Char => (4, 4),
            ValType::Str | ValType::Slice { .. } => (ptr_sz * 2, ptr_sz),
            ValType::Ptr { .. } | ValType::Ref { .. } | ValType::QReg(_) | ValType::Mps { .. } => {
                (ptr_sz, ptr_sz)
            }
            ValType::QBit => (align_up(ptr_sz + 4, ptr_sz), ptr_sz),
            ValType::Closure { .. } => (ptr_sz * 2 + 64, ptr_sz),
            ValType::Array { elem, len } => {
                let (es, ea) = self.size_and_align(elem);
                (align_up(es, ea) * len, ea)
            }
            ValType::Tuple(ts) => self.tuple_size_align(ts),
            ValType::Struct(name) => {
                if let Some(st) = self.structs.get(name) {
                    (st.total_size, st.total_align)
                } else {
                    (8, 8)
                }
            }
            ValType::SoaTable(name) => {
                let n_cols = self
                    .soa_tables
                    .get(name)
                    .map(|t| t.fields.len() as u64)
                    .unwrap_or(0);
                ((1 + n_cols) * ptr_sz, ptr_sz)
            }
            ValType::Enum(name) => {
                if let Some(en) = self.enums.get(name) {
                    if en.max_payload_bytes == 0 {
                        (4, 4)
                    } else {
                        let total = align_up(8 + en.max_payload_bytes, 8);
                        (total, 8)
                    }
                } else {
                    (8, 4)
                }
            }
            ValType::Tensor { rank, .. } => {
                let r = (*rank).max(1) as u64;
                let sz = ptr_sz + ptr_sz + r * ptr_sz + 1;
                (align_up(sz, ptr_sz), ptr_sz)
            }
        }
    }

    fn tuple_size_align(&self, ts: &[ValType]) -> (u64, u64) {
        if ts.is_empty() {
            return (1, 1);
        }
        let mut off = 0u64;
        let mut max_align = 1u64;
        for t in ts {
            let (s, a) = self.size_and_align(t);
            max_align = max_align.max(a);
            off = align_up(off, a);
            off += s;
        }
        (align_up(off, max_align), max_align)
    }

    pub fn from_type_expr(&mut self, te: &TypeExpr) -> ValType {
        self.from_type_expr_subst(te, &HashMap::new())
    }

    /// Canonical ABI type string preserving static tensor extents (e.g. `tensor<2:f32>[2,2]` vs
    /// `tensor<2:f32>[100,100]`) so hot-reload ABI hashing catches static shape mismatches!
    pub fn canonical_abi_val_str(ty: &ValType) -> String {
        match ty {
            ValType::Void => "void".to_string(),
            ValType::Bool => "bool".to_string(),
            ValType::Int(w) => format!("i{w}"),
            ValType::UInt(w) => format!("u{w}"),
            ValType::Float(w) => format!("f{w}"),
            ValType::Bit1 => "b1".to_string(),
            ValType::Trit2 => "t2".to_string(),
            ValType::Char => "char".to_string(),
            ValType::Str => "str".to_string(),
            ValType::Ptr { is_mut, inner } => format!(
                "{}({})",
                if *is_mut { "ptr_mut" } else { "ptr_const" },
                Self::canonical_abi_val_str(inner)
            ),
            ValType::Ref { is_mut, inner } => format!(
                "{}({})",
                if *is_mut { "ref_mut" } else { "ref_const" },
                Self::canonical_abi_val_str(inner)
            ),
            ValType::Slice { is_mut, elem } => format!(
                "{}({})",
                if *is_mut { "slice_mut" } else { "slice_const" },
                Self::canonical_abi_val_str(elem)
            ),
            ValType::Array { elem, len } => {
                format!("[{};{len}]", Self::canonical_abi_val_str(elem))
            }
            ValType::Tuple(ts) => {
                let ps: Vec<String> = ts.iter().map(Self::canonical_abi_val_str).collect();
                format!("({})", ps.join(","))
            }
            ValType::Struct(n) => format!("struct:{n}"),
            ValType::SoaTable(n) => format!("soa:{n}"),
            ValType::Enum(n) => format!("enum:{n}"),
            ValType::Tensor { elem, rank } => {
                format!("tensor<{rank}:{}>", Self::canonical_abi_val_str(elem))
            }
            ValType::Mps { elem } => format!("mps<{}>", Self::canonical_abi_val_str(elem)),
            ValType::QReg(n) => format!("qreg<{n}>"),
            ValType::QBit => "qbit".to_string(),
            ValType::Closure { params, ret, .. } => {
                let ps: Vec<String> = params.iter().map(Self::canonical_abi_val_str).collect();
                format!("fn({})->{}", ps.join(","), Self::canonical_abi_val_str(ret))
            }
        }
    }

    pub fn abi_type_str_for_type_expr(
        &mut self,
        te: &TypeExpr,
        subst: &HashMap<String, ValType>,
    ) -> String {
        match &te.base {
            BaseType::Tensor { elem, dims } => {
                let es = self.abi_type_str_for_type_expr(elem, subst);
                let ds: Vec<String> = dims
                    .iter()
                    .map(|d| {
                        Self::eval_const_int_expr(d, &self.consts_int)
                            .map(|v| v.to_string())
                            .unwrap_or_else(|| "*".to_string())
                    })
                    .collect();
                format!("tensor<{}:{es}>[{}]", dims.len(), ds.join(","))
            }
            BaseType::Mps { elem, .. } => {
                format!("mps<{}>", self.abi_type_str_for_type_expr(elem, subst))
            }
            BaseType::Ref { is_mut, inner } => match inner.as_ref() {
                RefInner::Slice { elem, len } => {
                    let es = self.abi_type_str_for_type_expr(elem, subst);
                    if let Some(len_expr) = len {
                        if let Some(n) = Self::eval_const_int_expr(len_expr, &self.consts_int) {
                            return format!(
                                "{}([{es};{n}])",
                                if *is_mut { "ref_mut" } else { "ref_const" }
                            );
                        }
                    }
                    format!(
                        "{}({es})",
                        if *is_mut { "slice_mut" } else { "slice_const" }
                    )
                }
                RefInner::Type(t) => format!(
                    "{}({})",
                    if *is_mut { "ref_mut" } else { "ref_const" },
                    self.abi_type_str_for_type_expr(t, subst)
                ),
            },
            BaseType::Ptr { is_mut, inner } => format!(
                "{}({})",
                if *is_mut { "ptr_mut" } else { "ptr_const" },
                self.abi_type_str_for_type_expr(inner, subst)
            ),
            BaseType::Array { elem, len } => {
                let es = self.abi_type_str_for_type_expr(elem, subst);
                let n = Self::eval_const_int_expr(len, &self.consts_int).unwrap_or(0);
                format!("[{es};{n}]")
            }
            BaseType::Tuple(ts) => {
                let ps: Vec<String> = ts
                    .iter()
                    .map(|t| self.abi_type_str_for_type_expr(t, subst))
                    .collect();
                format!("({})", ps.join(","))
            }
            BaseType::Fn { params, ret, .. } => {
                let ps: Vec<String> = params
                    .iter()
                    .map(|p| self.abi_type_str_for_type_expr(p, subst))
                    .collect();
                let rs = ret
                    .as_ref()
                    .map(|r| self.abi_type_str_for_type_expr(r, subst))
                    .unwrap_or_else(|| "void".to_string());
                format!("fn({})->{rs}", ps.join(","))
            }
            BaseType::Named { path, type_args } if type_args.is_empty() => {
                let name = path.as_joined();
                if !subst.contains_key(&name) {
                    if let Some(abi_s) = self.alias_abi_strs.get(&name) {
                        return abi_s.clone();
                    }
                }
                let vt = self.from_type_expr_subst(te, subst);
                Self::canonical_abi_val_str(&vt)
            }
            _ => {
                let vt = self.from_type_expr_subst(te, subst);
                Self::canonical_abi_val_str(&vt)
            }
        }
    }

    pub fn from_type_expr_subst(&mut self, te: &TypeExpr, subst: &HashMap<String, ValType>) -> ValType {
        match &te.base {
            BaseType::Unit => ValType::Void,
            BaseType::QBit => ValType::QBit,
            BaseType::QReg { dim } => {
                let n = Self::eval_const_dim_u64(dim, &self.consts_int).unwrap_or(1);
                ValType::QReg(n)
            }
            BaseType::Tensor { elem, dims } => ValType::Tensor {
                elem: Box::new(self.from_type_expr_subst(elem, subst)),
                rank: dims.len(),
            },
            BaseType::Mps { elem, .. } => ValType::Mps {
                elem: Box::new(self.from_type_expr_subst(elem, subst)),
            },
            BaseType::Ref { is_mut, inner } => match inner.as_ref() {
                RefInner::Slice { elem, len } => {
                    let e = self.from_type_expr_subst(elem, subst);
                    if let Some(len_expr) = len {
                        if let ExprKind::Literal(Literal::Int { value, .. }) = &len_expr.kind {
                            return ValType::Ref {
                                is_mut: *is_mut,
                                inner: Box::new(ValType::Array {
                                    elem: Box::new(e),
                                    len: *value,
                                }),
                            };
                        }
                    }
                    ValType::Slice {
                        is_mut: *is_mut,
                        elem: Box::new(e),
                    }
                }
                RefInner::Type(t) => ValType::Ref {
                    is_mut: *is_mut,
                    inner: Box::new(self.from_type_expr_subst(t, subst)),
                },
            },
            BaseType::Ptr { is_mut, inner } => ValType::Ptr {
                is_mut: *is_mut,
                inner: Box::new(self.from_type_expr_subst(inner, subst)),
            },
            BaseType::Array { elem, len } => {
                let n = match &len.kind {
                    ExprKind::Literal(Literal::Int { value, .. }) => *value,
                    _ => 0,
                };
                ValType::Array {
                    elem: Box::new(self.from_type_expr_subst(elem, subst)),
                    len: n,
                }
            }
            BaseType::Tuple(ts) => ValType::Tuple(
                ts.iter()
                    .map(|t| self.from_type_expr_subst(t, subst))
                    .collect(),
            ),
            BaseType::Fn { params, ret, region } => ValType::Closure {
                params: params
                    .iter()
                    .map(|p| self.from_type_expr_subst(p, subst))
                    .collect(),
                ret: Box::new(
                    ret.as_ref()
                        .map(|r| self.from_type_expr_subst(r, subst))
                        .unwrap_or(ValType::Void),
                ),
                mode: te.mode.unwrap_or_else(|| {
                    if region.is_some() || te.region.is_some() {
                        Mode::Aff
                    } else {
                        Mode::Copy
                    }
                }),
            },
            BaseType::Named { path, type_args } => {
                let name = path.as_joined();
                if let Some(sub) = subst.get(&name) {
                    return sub.clone();
                }
                if !type_args.is_empty() {
                    let arg_tys: Vec<ValType> = type_args
                        .iter()
                        .map(|ta| self.from_type_expr_subst(ta, subst))
                        .collect();
                    if let Some(mangled) = self.monomorphize_struct(&name, &arg_tys) {
                        return ValType::Struct(mangled);
                    }
                    if let Some(mangled) = self.monomorphize_enum(&name, &arg_tys) {
                        return ValType::Enum(mangled);
                    }
                }
                self.resolve_named(&name)
            }
        }
    }

    pub fn from_cast_type(&mut self, ct: &CastType) -> ValType {
        match ct {
            CastType::Path(p) => self.resolve_named(&p.as_joined()),
            CastType::Ptr { is_mut, inner } => ValType::Ptr {
                is_mut: *is_mut,
                inner: Box::new(self.from_cast_type(inner)),
            },
            CastType::Paren(t) => self.from_type_expr(t),
        }
    }

    pub fn from_hir_type(&mut self, ht: &HirType) -> Option<ValType> {
        match ht {
            HirType::Unit => Some(ValType::Void),
            HirType::Bool => Some(ValType::Bool),
            HirType::Int(w) => Some(ValType::Int(*w)),
            HirType::UInt(w) => Some(ValType::UInt(*w)),
            HirType::Float(w) => Some(ValType::Float(*w)),
            HirType::Bit1 => Some(ValType::Bit1),
            HirType::Trit2 => Some(ValType::Trit2),
            HirType::Str => Some(ValType::Str),
            HirType::Char => Some(ValType::Char),
            HirType::QBit => Some(ValType::QBit),
            HirType::QReg { dim, .. } => Some(ValType::QReg(dim.unwrap_or(1))),
            HirType::Tensor { elem, rank, .. } => Some(ValType::Tensor {
                elem: Box::new(self.from_hir_type(elem)?),
                rank: *rank,
            }),
            HirType::Mps { elem } => Some(ValType::Mps {
                elem: Box::new(self.from_hir_type(elem)?),
            }),
            HirType::Ref { inner, .. } => match inner.as_ref() {
                HirType::Slice { elem } => Some(ValType::Slice {
                    is_mut: false,
                    elem: Box::new(self.from_hir_type(elem)?),
                }),
                other => Some(ValType::Ref {
                    is_mut: false,
                    inner: Box::new(self.from_hir_type(other)?),
                }),
            },
            HirType::MutRef { inner, .. } => match inner.as_ref() {
                HirType::Slice { elem } => Some(ValType::Slice {
                    is_mut: true,
                    elem: Box::new(self.from_hir_type(elem)?),
                }),
                other => Some(ValType::Ref {
                    is_mut: true,
                    inner: Box::new(self.from_hir_type(other)?),
                }),
            },
            HirType::Slice { elem } => Some(ValType::Slice {
                is_mut: false,
                elem: Box::new(self.from_hir_type(elem)?),
            }),
            HirType::RefSlice { elem, is_mut, .. } => Some(ValType::Slice {
                is_mut: *is_mut,
                elem: Box::new(self.from_hir_type(elem)?),
            }),
            HirType::Ptr { is_mut, inner } => Some(ValType::Ptr {
                is_mut: *is_mut,
                inner: Box::new(self.from_hir_type(inner)?),
            }),
            HirType::Array { elem, len } => Some(ValType::Array {
                elem: Box::new(self.from_hir_type(elem)?),
                len: (*len)?,
            }),
            HirType::Tuple(ts) => {
                let mut out = Vec::with_capacity(ts.len());
                for t in ts {
                    out.push(self.from_hir_type(t)?);
                }
                Some(ValType::Tuple(out))
            }
            HirType::Struct { name, fields, .. } => {
                if self.structs.contains_key(name) {
                    Some(ValType::Struct(name.clone()))
                } else if self.generic_structs.contains_key(name) {
                    // Try to recover concrete type args from fields if monomorphized in HIR
                    let mut concrete_args = Vec::new();
                    if let Some((_, _, decl)) = self.generic_structs.get(name).cloned() {
                        for tp in &decl.type_params {
                            if let TypeParamKind::Type { name: tp_name, .. } = &tp.kind {
                                // Find a field whose AST TypeExpr is `tp_name`
                                let mut found = None;
                                for (df, (_, hft, _)) in decl.fields.iter().zip(fields.iter()) {
                                    if let BaseType::Named { path, .. } = &df.ty.base {
                                        if path.as_joined() == *tp_name {
                                            found = self.from_hir_type(hft);
                                            break;
                                        }
                                    }
                                }
                                if let Some(vt) = found {
                                    concrete_args.push(vt);
                                }
                            }
                        }
                    }
                    if !concrete_args.is_empty() {
                        self.monomorphize_struct(name, &concrete_args)
                            .map(ValType::Struct)
                    } else {
                        None
                    }
                } else {
                    Some(ValType::Struct(name.clone()))
                }
            }
            HirType::SoaTable { name, .. } => Some(ValType::SoaTable(name.clone())),
            HirType::Enum { name, .. } => {
                if self.enums.contains_key(name) {
                    Some(ValType::Enum(name.clone()))
                } else {
                    None
                }
            }
            HirType::Fn {
                mode, params, ret, ..
            } => {
                let mut ps = Vec::with_capacity(params.len());
                for p in params {
                    ps.push(self.from_hir_type(p)?);
                }
                let r = self.from_hir_type(ret)?;
                Some(ValType::Closure {
                    params: ps,
                    ret: Box::new(r),
                    mode: *mode,
                })
            }
            HirType::Named(n) => Some(self.resolve_named(n)),
            HirType::Infer(_)
            | HirType::Never
            | HirType::Range { .. }
            | HirType::TypeParam { .. } => None,
        }
    }

    pub fn resolve_named(&self, name: &str) -> ValType {
        match name {
            "bool" => ValType::Bool,
            "char" => ValType::Char,
            "str" => ValType::Str,
            "i8" => ValType::Int(8),
            "i16" => ValType::Int(16),
            "i32" => ValType::Int(32),
            "i64" => ValType::Int(64),
            "isize" => ValType::Int(self.target.ptr_bits()),
            "u8" => ValType::UInt(8),
            "u16" => ValType::UInt(16),
            "u32" => ValType::UInt(32),
            "u64" => ValType::UInt(64),
            "usize" => ValType::UInt(self.target.ptr_bits()),
            "f16" => ValType::Float(16),
            "f32" => ValType::Float(32),
            "f64" => ValType::Float(64),
            "b1" => ValType::Bit1,
            "t2" => ValType::Trit2,
            _ => {
                if self.structs.contains_key(name) {
                    ValType::Struct(name.to_string())
                } else if self.soa_tables.contains_key(name) {
                    ValType::SoaTable(name.to_string())
                } else if self.enums.contains_key(name) {
                    ValType::Enum(name.to_string())
                } else if let Some(alias) = self.aliases.get(name) {
                    alias.clone()
                } else {
                    ValType::Struct(name.to_string())
                }
            }
        }
    }

    /// Classifies how a struct value is passed/returned in `extern "C"` ABI.
    pub fn c_abi_struct_mode(&self, name: &str) -> CStructAbi {
        let Some(st) = self.structs.get(name) else {
            return CStructAbi::Direct { size: 8 };
        };
        let (sz, _) = self.size_and_align(&ValType::Struct(name.to_string()));

        match self.target {
            Target::NativeArm64 => {
                // HFA: all f32 or all f64, 1..=4 fields (never HFA when packed or explicitly offset-padded)
                if !st.uses_packed_llvm_repr && !st.fields.is_empty() && st.fields.len() <= 4 {
                    if st.fields.iter().all(|(_, t)| *t == ValType::Float(64)) {
                        return CStructAbi::Arm64Hfa {
                            elem_ir: "double",
                            count: st.fields.len(),
                        };
                    }
                    if st.fields.iter().all(|(_, t)| *t == ValType::Float(32)) {
                        return CStructAbi::Arm64Hfa {
                            elem_ir: "float",
                            count: st.fields.len(),
                        };
                    }
                }
                if sz <= 8 {
                    let ret_ir = match sz {
                        1 => "i8",
                        2 => "i16",
                        3 => "i24",
                        4 => "i32",
                        _ => "i64",
                    };
                    CStructAbi::Arm64IntSmall { size: sz, ret_ir }
                } else if sz <= 16 {
                    CStructAbi::Arm64IntPair { size: sz }
                } else {
                    CStructAbi::Indirect { size: sz, byval: false }
                }
            }
            Target::X86_64 => {
                if sz > 16 {
                    return CStructAbi::Indirect { size: sz, byval: true };
                }
                // Classify up to two 8-byte eightbytes on SysV x86_64
                let eb0 = self.classify_x86_eightbyte(&st.fields, 0, 8, sz.min(8));
                if sz <= 8 {
                    CStructAbi::X86Flat {
                        size: sz,
                        parts: vec![eb0],
                    }
                } else {
                    let eb1 = self.classify_x86_eightbyte(&st.fields, 8, 16, sz - 8);
                    CStructAbi::X86Flat {
                        size: sz,
                        parts: vec![eb0, eb1],
                    }
                }
            }
            Target::Wasm32 => {
                if st.fields.len() == 1 && st.fields[0].1.is_wasm_scalar() {
                    CStructAbi::WasmScalar(self.ir_ty(&st.fields[0].1))
                } else {
                    CStructAbi::Indirect { size: sz, byval: true }
                }
            }
            Target::Nvptx64 => CStructAbi::Direct { size: sz },
        }
    }

    fn classify_x86_eightbyte(
        &self,
        fields: &[(String, ValType)],
        lo: u64,
        hi: u64,
        eb_bytes: u64,
    ) -> String {
        let mut fts = Vec::new();
        let mut off = 0u64;
        for (_, t) in fields {
            let (s, a) = self.size_and_align(t);
            off = align_up(off, a);
            if off >= lo && off < hi {
                fts.push(t.clone());
            }
            off += s;
        }
        if !fts.is_empty() && fts.iter().all(|t| matches!(t, ValType::Float(_))) {
            if fts == [ValType::Float(64)] {
                return "double".to_string();
            }
            if fts == [ValType::Float(32)] {
                return "float".to_string();
            }
            if fts == [ValType::Float(32), ValType::Float(32)] {
                return "<2 x float>".to_string();
            }
        }
        match eb_bytes {
            1 => "i8".to_string(),
            2 => "i16".to_string(),
            3 | 4 => "i32".to_string(),
            _ => "i64".to_string(),
        }
    }

    pub fn needs_aff_drop(&self, ty: &ValType) -> bool {
        match ty {
            ValType::Tensor { .. } | ValType::Mps { .. } | ValType::QReg(_) => true,
            ValType::Closure { mode, .. } => *mode != Mode::Copy,
            ValType::Tuple(ts) => ts.iter().any(|t| self.needs_aff_drop(t)),
            ValType::Struct(name) => self
                .structs
                .get(name)
                .is_some_and(|st| st.fields.iter().any(|(_, ft)| self.needs_aff_drop(ft))),
            ValType::Enum(name) => self.enums.get(name).is_some_and(|en| {
                en.variants
                    .iter()
                    .any(|(_, pts)| pts.iter().any(|pt| self.needs_aff_drop(pt)))
            }),
            ValType::Array { elem, .. } => self.needs_aff_drop(elem),
            _ => false,
        }
    }
}

impl ValType {
    fn is_wasm_scalar(&self) -> bool {
        matches!(
            self,
            ValType::Bool
                | ValType::Int(_)
                | ValType::UInt(_)
                | ValType::Float(_)
                | ValType::Char
                | ValType::Ptr { .. }
                | ValType::Ref { .. }
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CStructAbi {
    Direct { size: u64 },
    Arm64Hfa { elem_ir: &'static str, count: usize },
    Arm64IntSmall { size: u64, ret_ir: &'static str },
    Arm64IntPair { size: u64 },
    X86Flat { size: u64, parts: Vec<String> },
    WasmScalar(String),
    Indirect { size: u64, byval: bool },
}

pub fn checked_align_up(v: u64, align: u64) -> Option<u64> {
    if align <= 1 {
        Some(v)
    } else {
        v.checked_add(align - 1).map(|x| x & !(align - 1))
    }
}

pub fn align_up(v: u64, align: u64) -> u64 {
    checked_align_up(v, align).unwrap_or(u64::MAX)
}
