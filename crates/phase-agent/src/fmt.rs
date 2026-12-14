use std::fmt::Write;

use phase_ast::*;
use phase_graph::{EdgeKind, GraphIr, ast_to_graph};
use phase_lexer::{LexError, tokenize};
use phase_parser::{ParseDiag, parse_program};
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum FormatError {
    #[error("lexer error: {0}")]
    Lex(#[from] LexError),
    #[error("parse error: {0:?}")]
    Parse(Vec<ParseDiag>),
}

#[derive(Debug, Clone)]
struct CommentEntry {
    line: u32,
    is_standalone: bool,
    text: String,
    used: bool,
}

pub fn format_source(src: &str) -> Result<String, FormatError> {
    let tokens = tokenize(0, src)?;
    let prog = parse_program(&tokens).map_err(FormatError::Parse)?;
    Ok(format_source_preserving_comments(src, &prog))
}

/// Formats an AST `Program` while preserving standalone and inline comments from `src`.
pub fn format_source_preserving_comments(src: &str, prog: &Program) -> String {
    let comments = extract_comments(src);
    let line_starts = compute_line_starts(src);
    let mut f = Formatter::with_line_starts(comments, line_starts);
    f.format_program_inner(prog);
    f.finish()
}

pub fn format_program(prog: &Program) -> String {
    let mut f = Formatter::new(Vec::new());
    f.format_program_inner(prog);
    f.finish()
}

fn compute_line_starts(src: &str) -> Vec<usize> {
    let mut starts = vec![0usize];
    for (idx, b) in src.bytes().enumerate() {
        if b == b'\n' {
            starts.push(idx + 1);
        }
    }
    starts
}

/// Checks structural AST equality ignoring `NodeId` numbering differences and `Span` locations.
pub fn ast_structurally_eq(a: &Program, b: &Program) -> bool {
    let mut ga = ast_to_graph(a);
    let mut gb = ast_to_graph(b);
    normalize_graph_for_structural_eq(&mut ga);
    normalize_graph_for_structural_eq(&mut gb);
    ga == gb
}

/// Checks structural Graph IR equality ignoring source byte/line/col spans.
pub fn graph_structurally_eq(a: &GraphIr, b: &GraphIr) -> bool {
    let mut ga = a.clone();
    let mut gb = b.clone();
    normalize_graph_for_structural_eq(&mut ga);
    normalize_graph_for_structural_eq(&mut gb);
    ga == gb
}

fn normalize_graph_for_structural_eq(g: &mut GraphIr) {
    for sp in &mut g.spans {
        sp.start_byte = 0;
        sp.end_byte = 0;
        sp.line = 1;
        sp.col = 1;
    }
    // Strip auxiliary span-id tags (`s:...`) from TypeRef aux_str while keeping mode tags (`m:...`)
    for s in &mut g.strings {
        if s.starts_with("m:") || s.contains(";s:") {
            if let Some((m_part, _)) = s.split_once(";s:") {
                *s = m_part.to_string();
            }
        }
    }
    // Recompute edge sort order cleanly
    g.edges
        .sort_by_key(|e| (e.src, e.order, e.kind as u8, e.slot as u8, e.dst));
    let _ = EdgeKind::AstChild;
}

fn extract_comments(src: &str) -> Vec<CommentEntry> {
    let mut comments = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1u32;
    let mut line_has_code = false;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            line_has_code = false;
            i += 1;
            continue;
        }
        if b == b' ' || b == b'\t' || b == b'\r' {
            i += 1;
            continue;
        }
        if b == b'"' {
            line_has_code = true;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'\n' {
                    line += 1;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if b == b'\'' {
            line_has_code = true;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'\'' {
                    i += 1;
                    break;
                }
                if bytes[i] == b'\n' {
                    break;
                }
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            let start = i;
            let c_line = line;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            let text = src[start..i].trim_end().to_string();
            comments.push(CommentEntry {
                line: c_line,
                is_standalone: !line_has_code,
                text,
                used: false,
            });
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let start = i;
            let c_line = line;
            let was_standalone = !line_has_code;
            i += 2;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    if bytes[i] == b'\n' {
                        line += 1;
                    }
                    i += 1;
                }
            }
            let text = src[start..i].trim_end().to_string();
            comments.push(CommentEntry {
                line: c_line,
                is_standalone: was_standalone,
                text,
                used: false,
            });
            continue;
        }
        line_has_code = true;
        i += 1;
    }
    comments
}

struct Formatter {
    out: String,
    indent: usize,
    comments: Vec<CommentEntry>,
    line_starts: Vec<usize>,
}

impl Formatter {
    fn new(comments: Vec<CommentEntry>) -> Self {
        Self {
            out: String::new(),
            indent: 0,
            comments,
            line_starts: Vec::new(),
        }
    }

    fn with_line_starts(comments: Vec<CommentEntry>, line_starts: Vec<usize>) -> Self {
        Self {
            out: String::new(),
            indent: 0,
            comments,
            line_starts,
        }
    }

    fn byte_to_line(&self, byte_off: u32) -> Option<u32> {
        if self.line_starts.is_empty() || byte_off == 0 {
            return None;
        }
        let target = (byte_off as usize).saturating_sub(1);
        let idx = match self.line_starts.binary_search(&target) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        Some((idx + 1) as u32)
    }

    fn span_end_line(&self, sp: phase_lexer::Span) -> Option<u32> {
        if sp.line == 0 || sp.end == 0 {
            return None;
        }
        self.byte_to_line(sp.end).map(|l| l.max(sp.line))
    }

    fn finish(mut self) -> String {
        self.emit_standalone_comments_before(u32::MAX);
        while self.out.ends_with('\n') {
            self.out.pop();
        }
        if !self.out.is_empty() {
            self.out.push('\n');
        }
        self.out
    }

    fn push_indent(&mut self) {
        for _ in 0..self.indent {
            self.out.push_str("  ");
        }
    }

    fn emit_standalone_comments_before(&mut self, before_line: u32) {
        if before_line == 0 {
            return;
        }
        for c in &mut self.comments {
            if !c.used && c.is_standalone && c.line < before_line {
                c.used = true;
                for _ in 0..self.indent {
                    self.out.push_str("  ");
                }
                self.out.push_str(&c.text);
                self.out.push('\n');
            }
        }
    }

    fn emit_inline_comment_on(&mut self, line: u32) {
        if line == 0 {
            return;
        }
        for c in &mut self.comments {
            if !c.used && !c.is_standalone && c.line == line {
                c.used = true;
                self.out.push(' ');
                self.out.push_str(&c.text);
            }
        }
    }

    fn format_program_inner(&mut self, prog: &Program) {
        for (i, item) in prog.items.iter().enumerate() {
            if i > 0 {
                self.out.push('\n');
            }
            self.emit_standalone_comments_before(item.span.line);
            self.format_item(item);
        }
    }

    fn format_item(&mut self, item: &Item) {
        for attr in &item.attrs {
            self.emit_standalone_comments_before(attr.span.line);
            self.push_indent();
            self.format_attr(attr);
            self.emit_inline_comment_on(attr.span.line);
            self.out.push('\n');
        }
        self.push_indent();
        if item.is_pub {
            self.out.push_str("pub ");
        }
        let item_end = self.span_end_line(item.span).unwrap_or(item.span.line);
        match &item.body {
            ItemBody::Mod { name } => {
                let _ = write!(self.out, "mod {name};");
                self.emit_inline_comment_on(item.span.line);
            }
            ItemBody::Use(up) => {
                self.out.push_str("use ");
                self.format_path(&up.path);
                if let Some(group) = &up.group {
                    self.out.push_str("::{");
                    self.out.push_str(&group.join(", "));
                    self.out.push('}');
                }
                self.out.push(';');
                self.emit_inline_comment_on(item.span.line);
            }
            ItemBody::Const { name, ty, value } => {
                let _ = write!(self.out, "const {name}: ");
                self.format_type(ty);
                self.out.push_str(" = ");
                self.format_expr(value);
                self.out.push(';');
                self.emit_inline_comment_on(item_end);
                if item_end != item.span.line {
                    self.emit_inline_comment_on(item.span.line);
                }
            }
            ItemBody::TypeAlias {
                name,
                type_params,
                ty,
            } => {
                let _ = write!(self.out, "type {name}");
                self.format_type_params(type_params);
                self.out.push_str(" = ");
                self.format_type(ty);
                self.out.push(';');
                self.emit_inline_comment_on(item_end);
                if item_end != item.span.line {
                    self.emit_inline_comment_on(item.span.line);
                }
            }
            ItemBody::Struct(s) => {
                if let Some(m) = s.mode {
                    self.format_mode(m);
                    self.out.push(' ');
                }
                let _ = write!(self.out, "struct {}", s.name);
                self.format_type_params(&s.type_params);
                self.out.push_str(" {");
                self.emit_inline_comment_on(item.span.line);
                self.out.push('\n');
                self.indent += 1;
                for f in &s.fields {
                    self.emit_standalone_comments_before(f.span.line);
                    for a in &f.attrs {
                        self.push_indent();
                        self.format_attr(a);
                        self.out.push('\n');
                    }
                    self.push_indent();
                    if f.is_pub {
                        self.out.push_str("pub ");
                    }
                    let _ = write!(self.out, "{}: ", f.name);
                    self.format_type(&f.ty);
                    self.out.push(',');
                    self.emit_inline_comment_on(f.span.line);
                    self.out.push('\n');
                }
                if item.span.line > 0 {
                    let close_line = self
                        .span_end_line(item.span)
                        .unwrap_or_else(|| {
                            s.fields
                                .last()
                                .map(|f| f.span.line + 1)
                                .unwrap_or(item.span.line + 1)
                        });
                    self.emit_standalone_comments_before(close_line);
                }
                self.indent -= 1;
                self.push_indent();
                self.out.push('}');
                if item_end > item.span.line {
                    self.emit_inline_comment_on(item_end);
                }
            }
            ItemBody::SoaTable(s) => {
                if let Some(m) = s.mode {
                    self.format_mode(m);
                    self.out.push(' ');
                }
                let _ = write!(self.out, "soa table {}", s.name);
                self.format_type_params(&s.type_params);
                self.out.push_str(" {");
                self.emit_inline_comment_on(item.span.line);
                self.out.push('\n');
                self.indent += 1;
                for f in &s.fields {
                    self.emit_standalone_comments_before(f.span.line);
                    self.push_indent();
                    if f.is_cold {
                        self.out.push_str("@cold ");
                    }
                    if f.is_pub {
                        self.out.push_str("pub ");
                    }
                    let _ = write!(self.out, "{}: ", f.name);
                    self.format_type(&f.ty);
                    self.out.push(',');
                    self.emit_inline_comment_on(f.span.line);
                    self.out.push('\n');
                }
                if item.span.line > 0 {
                    let close_line = self
                        .span_end_line(item.span)
                        .unwrap_or_else(|| {
                            s.fields
                                .last()
                                .map(|f| f.span.line + 1)
                                .unwrap_or(item.span.line + 1)
                        });
                    self.emit_standalone_comments_before(close_line);
                }
                self.indent -= 1;
                self.push_indent();
                self.out.push('}');
                if item_end > item.span.line {
                    self.emit_inline_comment_on(item_end);
                }
            }
            ItemBody::Enum(e) => {
                if let Some(m) = e.mode {
                    self.format_mode(m);
                    self.out.push(' ');
                }
                let _ = write!(self.out, "enum {}", e.name);
                self.format_type_params(&e.type_params);
                self.out.push_str(" {");
                self.emit_inline_comment_on(item.span.line);
                self.out.push('\n');
                self.indent += 1;
                for v in &e.variants {
                    self.emit_standalone_comments_before(v.span.line);
                    self.push_indent();
                    self.out.push_str(&v.name);
                    if !v.payload.is_empty() {
                        self.out.push('(');
                        for (idx, p) in v.payload.iter().enumerate() {
                            if idx > 0 {
                                self.out.push_str(", ");
                            }
                            self.format_type(p);
                        }
                        self.out.push(')');
                    }
                    self.out.push(',');
                    self.emit_inline_comment_on(v.span.line);
                    self.out.push('\n');
                }
                if item.span.line > 0 {
                    let close_line = self
                        .span_end_line(item.span)
                        .unwrap_or_else(|| {
                            e.variants
                                .last()
                                .map(|v| v.span.line + 1)
                                .unwrap_or(item.span.line + 1)
                        });
                    self.emit_standalone_comments_before(close_line);
                }
                self.indent -= 1;
                self.push_indent();
                self.out.push('}');
                if item_end > item.span.line {
                    self.emit_inline_comment_on(item_end);
                }
            }
            ItemBody::Extern(ext) => {
                self.out.push_str("extern ");
                self.format_str_lit(&ext.abi);
                if ext.is_braced {
                    self.out.push_str(" {");
                    self.emit_inline_comment_on(item.span.line);
                    self.out.push('\n');
                    self.indent += 1;
                    for sig in &ext.sigs {
                        self.emit_standalone_comments_before(sig.span.line);
                        self.push_indent();
                        self.format_fn_sig(sig);
                        self.out.push(';');
                        self.emit_inline_comment_on(sig.span.line);
                        self.out.push('\n');
                    }
                    if item.span.line > 0 {
                        let close_line = self
                            .span_end_line(item.span)
                            .unwrap_or_else(|| {
                                ext.sigs
                                    .last()
                                    .map(|s| s.span.line + 1)
                                    .unwrap_or(item.span.line + 1)
                            });
                        self.emit_standalone_comments_before(close_line);
                    }
                    self.indent -= 1;
                    self.push_indent();
                    self.out.push('}');
                    if item_end > item.span.line {
                        self.emit_inline_comment_on(item_end);
                    }
                } else if let Some(sig) = ext.sigs.first() {
                    self.out.push(' ');
                    self.format_fn_sig(sig);
                    self.out.push(';');
                    self.emit_inline_comment_on(sig.span.line);
                }
            }
            ItemBody::Fn(f) => {
                self.format_fn_sig(&f.sig);
                let sig_end = self.span_end_line(f.sig.span).unwrap_or(f.sig.span.line);
                if !f.contracts.is_empty() || (f.body.span.line > sig_end && sig_end > 0) {
                    self.emit_inline_comment_on(sig_end);
                }
                self.format_contracts(&f.contracts);
                if f.contracts.is_empty() {
                    self.out.push(' ');
                } else {
                    self.out.push('\n');
                    self.push_indent();
                }
                self.format_block_inner(&f.body, false);
                if item_end > f.sig.span.line {
                    self.emit_inline_comment_on(item_end);
                }
            }
            ItemBody::QKernel(qk) => {
                let _ = write!(self.out, "qkernel {}(", qk.name);
                self.format_params(&qk.params);
                self.out.push(')');
                if let Some(rt) = &qk.ret_type {
                    self.out.push_str(" -> ");
                    self.format_type(rt);
                }
                if !qk.contracts.is_empty() || (qk.body.span.line > qk.span.line && qk.span.line > 0)
                {
                    self.emit_inline_comment_on(qk.span.line);
                }
                self.format_contracts(&qk.contracts);
                if qk.contracts.is_empty() {
                    self.out.push(' ');
                } else {
                    self.out.push('\n');
                    self.push_indent();
                }
                self.format_block_inner(&qk.body, false);
                if item_end > qk.span.line {
                    self.emit_inline_comment_on(item_end);
                }
            }
        }
        self.out.push('\n');
    }

    fn format_attr(&mut self, attr: &Attr) {
        let _ = write!(self.out, "#{}", attr.name);
        if !attr.args.is_empty() {
            self.out.push('(');
            self.format_args(&attr.args);
            self.out.push(')');
        }
    }

    fn format_mode(&mut self, mode: Mode) {
        self.out.push_str(match mode {
            Mode::Copy => "copy",
            Mode::Aff => "aff",
            Mode::Lin => "lin",
        });
    }

    fn format_path(&mut self, path: &Path) {
        self.out.push_str(&path.segments.join("::"));
    }

    fn format_type_params(&mut self, tps: &[TypeParam]) {
        if tps.is_empty() {
            return;
        }
        self.out.push('<');
        for (i, tp) in tps.iter().enumerate() {
            if i > 0 {
                self.out.push_str(", ");
            }
            match &tp.kind {
                TypeParamKind::Region { name } => {
                    let _ = write!(self.out, "@{name}");
                }
                TypeParamKind::Type { mode, name, bound } => {
                    if let Some(m) = mode {
                        self.format_mode(*m);
                        self.out.push(' ');
                    }
                    self.out.push_str(name);
                    if let Some(b) = bound {
                        let _ = write!(self.out, ": {b}");
                    }
                }
            }
        }
        self.out.push('>');
    }

    fn format_params(&mut self, params: &[Param]) {
        for (i, p) in params.iter().enumerate() {
            if i > 0 {
                self.out.push_str(", ");
            }
            if p.is_mut {
                self.out.push_str("mut ");
            }
            let _ = write!(self.out, "{}: ", p.name);
            self.format_type(&p.ty);
        }
    }

    fn format_fn_sig(&mut self, sig: &FnSig) {
        let _ = write!(self.out, "fn {}", sig.name);
        self.format_type_params(&sig.type_params);
        self.out.push('(');
        self.format_params(&sig.params);
        self.out.push(')');
        if let Some(r) = &sig.in_region {
            let _ = write!(self.out, " in {r}");
        }
        if let Some(rt) = &sig.ret_type {
            self.out.push_str(" -> ");
            self.format_type(rt);
        }
    }

    fn format_contracts(&mut self, contracts: &[ContractClause]) {
        for c in contracts {
            self.out.push('\n');
            self.emit_standalone_comments_before(c.span.line);
            self.push_indent();
            self.out.push_str("  ");
            match c.kind {
                ContractKind::Requires => self.out.push_str("requires "),
                ContractKind::Ensures => self.out.push_str("ensures "),
            }
            self.format_expr(&c.expr);
            let c_end = self.span_end_line(c.span).unwrap_or(c.span.line);
            self.emit_inline_comment_on(c_end);
        }
    }

    fn format_type(&mut self, ty: &TypeExpr) {
        if let Some(m) = ty.mode {
            self.format_mode(m);
            self.out.push(' ');
        }
        self.format_base_type(&ty.base);
        if let Some(r) = &ty.region {
            let _ = write!(self.out, "@{r}");
        }
    }

    fn format_base_type(&mut self, base: &BaseType) {
        match base {
            BaseType::Named { path, type_args } => {
                self.format_path(path);
                if !type_args.is_empty() {
                    self.out.push('<');
                    for (i, t) in type_args.iter().enumerate() {
                        if i > 0 {
                            self.out.push_str(", ");
                        }
                        self.format_type(t);
                    }
                    self.out.push('>');
                }
            }
            BaseType::QBit => self.out.push_str("qbit"),
            BaseType::QReg { dim } => {
                self.out.push_str("qreg<");
                self.format_const_dim(dim);
                self.out.push('>');
            }
            BaseType::Tensor { elem, dims } => {
                self.out.push_str("tensor<");
                self.format_type(elem);
                self.out.push_str(">[");
                for (i, d) in dims.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.format_expr(d);
                }
                self.out.push(']');
            }
            BaseType::Mps { elem, length, chi } => {
                self.out.push_str("mps<");
                self.format_type(elem);
                self.out.push_str(">[");
                self.format_expr(length);
                self.out.push_str("; ");
                self.format_expr(chi);
                self.out.push(']');
            }
            BaseType::Ref { is_mut, inner } => {
                self.out.push('&');
                if *is_mut {
                    self.out.push_str("mut ");
                }
                match inner.as_ref() {
                    RefInner::Slice { elem, len } => {
                        self.out.push('[');
                        self.format_type(elem);
                        if let Some(l) = len {
                            self.out.push_str("; ");
                            self.format_expr(l);
                        }
                        self.out.push(']');
                    }
                    RefInner::Type(t) => self.format_type(t),
                }
            }
            BaseType::Ptr { is_mut, inner } => {
                self.out.push('*');
                if *is_mut {
                    self.out.push_str("mut ");
                }
                self.format_type(inner);
            }
            BaseType::Array { elem, len } => {
                self.out.push('[');
                self.format_type(elem);
                self.out.push_str("; ");
                self.format_expr(len);
                self.out.push(']');
            }
            BaseType::Unit => self.out.push_str("()"),
            BaseType::Tuple(ts) => {
                self.out.push('(');
                for (i, t) in ts.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.format_type(t);
                }
                self.out.push(')');
            }
            BaseType::Fn {
                region,
                params,
                ret,
            } => {
                self.out.push_str("fn");
                if let Some(r) = region {
                    let _ = write!(self.out, "@{r}");
                }
                self.out.push('(');
                for (i, p) in params.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.format_type(p);
                }
                self.out.push(')');
                if let Some(rt) = ret {
                    self.out.push_str(" -> ");
                    self.format_type(rt);
                }
            }
        }
    }

    fn format_const_dim(&mut self, dim: &ConstDim) {
        match dim {
            ConstDim::Int { raw, .. } => self.out.push_str(raw),
            ConstDim::Ident { name, .. } => self.out.push_str(name),
            ConstDim::Expr(e) => {
                self.out.push('(');
                self.format_expr(e);
                self.out.push(')');
            }
        }
    }

    fn format_cast_type(&mut self, ct: &CastType) {
        match ct {
            CastType::Path(p) => self.format_path(p),
            CastType::Ptr { is_mut, inner } => {
                self.out.push('*');
                if *is_mut {
                    self.out.push_str("mut ");
                }
                self.format_cast_type(inner);
            }
            CastType::Paren(t) => {
                self.out.push('(');
                self.format_type(t);
                self.out.push(')');
            }
        }
    }

    fn format_block(&mut self, blk: &Block) {
        self.format_block_inner(blk, true);
    }

    fn format_block_inner(&mut self, blk: &Block, emit_close_inline: bool) {
        let _ = emit_close_inline;
        self.out.push('{');
        self.emit_inline_comment_on(blk.span.line);
        self.out.push('\n');
        self.indent += 1;
        let len = blk.stmts.len();
        for (i, stmt) in blk.stmts.iter().enumerate() {
            let sline = stmt_line(stmt);
            self.emit_standalone_comments_before(stmt_first_line(stmt));
            let is_last_stmt = i + 1 == len;
            let next_starts_with_brace = if let Some(next_stmt) = blk.stmts.get(i + 1) {
                stmt_starts_with_brace(next_stmt)
            } else if let Some(tail) = &blk.tail {
                tail_starts_with_brace(tail)
            } else {
                false
            };
            let needs_semi = match stmt {
                Stmt::Tail(_) => {
                    (is_last_stmt && blk.tail.is_none()) || next_starts_with_brace
                }
                _ => false,
            };
            self.format_stmt(stmt, needs_semi);
            let s_end = self.stmt_end_line(stmt).unwrap_or(sline);
            self.emit_inline_comment_on(sline);
            if s_end > sline {
                self.emit_inline_comment_on(s_end);
            }
            self.out.push('\n');
        }
        if let Some(tail) = &blk.tail {
            let tline = tail_stmt_line(tail);
            self.emit_standalone_comments_before(tail_first_line(tail));
            self.push_indent();
            self.format_tail_stmt(tail);
            let t_end = self.tail_end_line(tail).unwrap_or(tline);
            self.emit_inline_comment_on(tline);
            if t_end > tline {
                self.emit_inline_comment_on(t_end);
            }
            self.out.push('\n');
        }
        let end_line = self
            .span_end_line(blk.span)
            .unwrap_or_else(|| blk_end_line_guess(blk));
        self.emit_standalone_comments_before(end_line);
        self.indent -= 1;
        self.push_indent();
        self.out.push('}');
    }

    fn stmt_end_line(&self, s: &Stmt) -> Option<u32> {
        match s {
            Stmt::Tail(t) => self.tail_end_line(t),
            Stmt::ParBlock { span, .. }
            | Stmt::ParFor { span, .. }
            | Stmt::For { span, .. }
            | Stmt::While { span, .. }
            | Stmt::Unsafe { span, .. } => self.span_end_line(*span),
        }
    }

    fn tail_end_line(&self, t: &TailStmt) -> Option<u32> {
        match t {
            TailStmt::Let { span, .. }
            | TailStmt::Assign { span, .. }
            | TailStmt::Return { span, .. }
            | TailStmt::Break { span, .. }
            | TailStmt::Continue { span, .. }
            | TailStmt::Invariant { span, .. }
            | TailStmt::Assert { span, .. } => self.span_end_line(*span),
            TailStmt::Expr(e) => self.span_end_line(e.span),
        }
    }

    fn format_stmt(&mut self, stmt: &Stmt, needs_semi: bool) {
        match stmt {
            Stmt::Tail(ts) => {
                if let TailStmt::Let { attrs, .. } = ts {
                    for a in attrs {
                        self.emit_standalone_comments_before(a.span.line);
                        self.push_indent();
                        self.format_attr(a);
                        self.emit_inline_comment_on(a.span.line);
                        self.out.push('\n');
                    }
                    if !attrs.is_empty() {
                        self.emit_standalone_comments_before(tail_stmt_line(ts));
                    }
                }
                self.push_indent();
                self.format_tail_stmt_inner(ts, false);
                if needs_semi {
                    self.out.push(';');
                }
            }
            Stmt::ParBlock { attrs, body, .. } => {
                for a in attrs {
                    self.emit_standalone_comments_before(a.span.line);
                    self.push_indent();
                    self.format_attr(a);
                    self.emit_inline_comment_on(a.span.line);
                    self.out.push('\n');
                }
                if !attrs.is_empty() {
                    self.emit_standalone_comments_before(stmt_line(stmt));
                }
                self.push_indent();
                self.out.push_str("par ");
                self.format_block(body);
            }
            Stmt::ParFor {
                attrs,
                var,
                iter,
                body,
                ..
            } => {
                for a in attrs {
                    self.emit_standalone_comments_before(a.span.line);
                    self.push_indent();
                    self.format_attr(a);
                    self.emit_inline_comment_on(a.span.line);
                    self.out.push('\n');
                }
                if !attrs.is_empty() {
                    self.emit_standalone_comments_before(stmt_line(stmt));
                }
                self.push_indent();
                let _ = write!(self.out, "par for {var} in ");
                self.format_expr_no_block_ambiguity(iter);
                self.out.push(' ');
                self.format_block(body);
            }
            Stmt::For {
                attrs,
                var,
                iter,
                body,
                ..
            } => {
                for a in attrs {
                    self.emit_standalone_comments_before(a.span.line);
                    self.push_indent();
                    self.format_attr(a);
                    self.emit_inline_comment_on(a.span.line);
                    self.out.push('\n');
                }
                if !attrs.is_empty() {
                    self.emit_standalone_comments_before(stmt_line(stmt));
                }
                self.push_indent();
                let _ = write!(self.out, "for {var} in ");
                self.format_expr_no_block_ambiguity(iter);
                self.out.push(' ');
                self.format_block(body);
            }
            Stmt::While { cond, body, .. } => {
                self.push_indent();
                self.out.push_str("while ");
                self.format_expr_no_block_ambiguity(cond);
                self.out.push(' ');
                self.format_block(body);
            }
            Stmt::Unsafe { body, .. } => {
                self.push_indent();
                self.out.push_str("unsafe ");
                self.format_block(body);
            }
        }
    }

    fn format_tail_stmt(&mut self, ts: &TailStmt) {
        if let TailStmt::Let { attrs, .. } = ts {
            for a in attrs {
                self.format_attr(a);
                self.out.push('\n');
                self.push_indent();
            }
        }
        self.format_tail_stmt_inner(ts, false);
    }

    fn format_tail_stmt_inner(&mut self, ts: &TailStmt, _emit_attrs: bool) {
        match ts {
            TailStmt::Let {
                is_mut,
                pattern,
                ty,
                init,
                ..
            } => {
                self.out.push_str("let ");
                if *is_mut {
                    self.out.push_str("mut ");
                }
                self.format_pattern(pattern);
                if let Some(t) = ty {
                    self.out.push_str(": ");
                    self.format_type(t);
                }
                self.out.push_str(" = ");
                self.format_expr(init);
            }
            TailStmt::Assign { lhs, op, rhs, .. } => {
                if !is_assign_lhs_unary(lhs) {
                    self.out.push('(');
                    self.format_expr(lhs);
                    self.out.push(')');
                } else {
                    self.format_expr(lhs);
                }
                let _ = write!(self.out, " {} ", op.as_str());
                self.format_expr(rhs);
            }
            TailStmt::Return { value, .. } => {
                self.out.push_str("return");
                if let Some(v) = value {
                    self.out.push(' ');
                    self.format_expr(v);
                }
            }
            TailStmt::Break { value, .. } => {
                self.out.push_str("break");
                if let Some(v) = value {
                    self.out.push(' ');
                    self.format_expr(v);
                }
            }
            TailStmt::Continue { .. } => self.out.push_str("continue"),
            TailStmt::Invariant { cond, .. } => {
                self.out.push_str("invariant ");
                self.format_expr(cond);
            }
            TailStmt::Assert { cond, .. } => {
                self.out.push_str("assert ");
                self.format_expr(cond);
            }
            TailStmt::Expr(e) => self.format_expr(e),
        }
    }

    fn format_pattern(&mut self, pat: &Pattern) {
        match &pat.kind {
            PatternKind::Path(p) => self.format_path(p),
            PatternKind::VariantTuple { path, patterns } => {
                self.format_path(path);
                self.out.push('(');
                for (i, p) in patterns.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.format_pattern(p);
                }
                self.out.push(')');
            }
            PatternKind::Tuple(patterns) => {
                self.out.push('(');
                for (i, p) in patterns.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.format_pattern(p);
                }
                self.out.push(')');
            }
            PatternKind::Wildcard => self.out.push('_'),
            PatternKind::Int { raw, .. } => self.out.push_str(raw),
            PatternKind::Char(c) => self.format_char_lit(*c),
            PatternKind::Bool(b) => self.out.push_str(if *b { "true" } else { "false" }),
        }
    }

    fn format_expr_no_block_ambiguity(&mut self, expr: &Expr) {
        if ends_with_block(expr) {
            self.out.push('(');
            self.format_expr(expr);
            self.out.push(')');
        } else {
            self.format_expr(expr);
        }
    }

    fn format_expr(&mut self, expr: &Expr) {
        self.format_expr_prec(expr, 0);
    }

    fn format_expr_prec(&mut self, expr: &Expr, min_prec: u8) {
        let p = expr_prec(expr);
        let need_parens = p < min_prec;
        if need_parens {
            self.out.push('(');
        }
        match &expr.kind {
            ExprKind::Literal(lit) => match lit {
                Literal::Int { raw, .. } | Literal::Float { raw, .. } => self.out.push_str(raw),
                Literal::Str(s) => self.format_str_lit(s),
                Literal::Char(c) => self.format_char_lit(*c),
                Literal::Bool(b) => self.out.push_str(if *b { "true" } else { "false" }),
            },
            ExprKind::Path(path) => self.format_path(path),
            ExprKind::Unit => self.out.push_str("()"),
            ExprKind::Tuple(elems) => {
                self.out.push('(');
                for (i, e) in elems.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.format_expr(e);
                }
                if elems.len() == 1 {
                    self.out.push(',');
                }
                self.out.push(')');
            }
            ExprKind::Array(elems) => {
                self.out.push('[');
                for (i, e) in elems.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.format_expr(e);
                }
                self.out.push(']');
            }
            ExprKind::Block(blk) => self.format_block(blk),
            ExprKind::Region { name, body, .. } => {
                let _ = write!(self.out, "region {name} ");
                self.format_block(body);
            }
            ExprKind::Alloc {
                ty,
                size,
                in_region,
            } => {
                self.out.push_str("alloc<");
                self.format_type(ty);
                self.out.push_str(">(");
                self.format_expr(size);
                self.out.push(')');
                if let Some(r) = in_region {
                    let _ = write!(self.out, " in {r}");
                }
            }
            ExprKind::QRegNew { dim } => {
                self.out.push_str("qreg<");
                self.format_const_dim(dim);
                self.out.push_str(">()");
            }
            ExprKind::TensorNew {
                elem_ty,
                dims,
                args,
            } => {
                self.out.push_str("tensor<");
                self.format_type(elem_ty);
                self.out.push_str(">[");
                for (i, d) in dims.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.format_expr(d);
                }
                self.out.push_str("](");
                self.format_args(args);
                self.out.push(')');
            }
            ExprKind::MpsNew {
                elem_ty,
                length,
                chi,
                args,
            } => {
                self.out.push_str("mps<");
                self.format_type(elem_ty);
                self.out.push_str(">[");
                self.format_expr(length);
                self.out.push_str("; ");
                self.format_expr(chi);
                self.out.push_str("](");
                self.format_args(args);
                self.out.push(')');
            }
            ExprKind::TensorContract { terms, out_indices } => {
                self.out.push_str("contract(");
                for (i, t) in terms.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(" * ");
                    }
                    let _ = write!(self.out, "{}[{}]", t.tensor, t.indices.join(", "));
                }
                let _ = write!(self.out, " -> [{}])", out_indices.join(", "));
            }
            ExprKind::Unary { op, expr: inner } => {
                match op {
                    UnaryOp::Not => self.out.push('!'),
                    UnaryOp::Neg => self.out.push('-'),
                    UnaryOp::Deref => self.out.push('*'),
                    UnaryOp::Ref => self.out.push('&'),
                    UnaryOp::RefMut => self.out.push_str("&mut "),
                }
                self.format_expr_prec(inner, 14);
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let op_prec = bin_prec(*op);
                if is_nonassoc_cmp(*op) {
                    self.format_expr_prec(lhs, op_prec + 1);
                    let _ = write!(self.out, " {} ", op.as_str());
                    self.format_expr_prec(rhs, op_prec + 1);
                } else {
                    self.format_expr_prec(lhs, op_prec);
                    let _ = write!(self.out, " {} ", op.as_str());
                    self.format_expr_prec(rhs, op_prec + 1);
                }
            }
            ExprKind::Range {
                inclusive,
                start,
                end,
            } => {
                self.format_expr_prec(start, 3);
                self.out.push_str(if *inclusive { "..=" } else { ".." });
                self.format_expr_prec(end, 3);
            }
            ExprKind::Cast { expr: inner, ty } => {
                self.format_expr_prec(inner, 13);
                self.out.push_str(" as ");
                self.format_cast_type(ty);
            }
            ExprKind::FieldAccess { target, field } => {
                self.format_expr_prec(target, 15);
                let _ = write!(self.out, ".{field}");
            }
            ExprKind::Index { target, indices } => {
                self.format_expr_prec(target, 15);
                self.out.push('[');
                for (i, idx) in indices.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.format_expr(idx);
                }
                self.out.push(']');
            }
            ExprKind::Call {
                callee,
                args,
                in_region,
            } => {
                self.format_expr_prec(callee, 15);
                self.out.push('(');
                self.format_args(args);
                self.out.push(')');
                if let Some(r) = in_region {
                    let _ = write!(self.out, " in {r}");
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
                        self.format_expr(cur);
                        break;
                    };
                    self.out.push_str("if ");
                    self.format_expr_no_block_ambiguity(cond);
                    self.out.push(' ');
                    self.format_block_inner(then_block, else_branch.is_none());
                    match else_branch {
                        Some(ElseBranch::Block(b)) => {
                            self.out.push_str(" else ");
                            self.format_block(b);
                            break;
                        }
                        Some(ElseBranch::If(nested)) => {
                            self.out.push_str(" else ");
                            cur = nested;
                        }
                        None => break,
                    }
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.out.push_str("match ");
                self.format_expr_no_block_ambiguity(scrutinee);
                self.out.push_str(" {");
                self.emit_inline_comment_on(expr.span.line);
                self.out.push('\n');
                self.indent += 1;
                for arm in arms {
                    self.emit_standalone_comments_before(arm.span.line);
                    self.push_indent();
                    self.format_pattern(&arm.pattern);
                    self.out.push_str(" => ");
                    self.format_expr(&arm.body);
                    self.out.push(',');
                    let arm_end = self.span_end_line(arm.span).unwrap_or(arm.span.line);
                    self.emit_inline_comment_on(arm_end);
                    self.out.push('\n');
                }
                if expr.span.line > 0 {
                    let close_line = self
                        .span_end_line(expr.span)
                        .unwrap_or_else(|| {
                            arms.last()
                                .map(|a| a.span.line + 1)
                                .unwrap_or(expr.span.line + 1)
                        });
                    self.emit_standalone_comments_before(close_line);
                }
                self.indent -= 1;
                self.push_indent();
                self.out.push('}');
            }
            ExprKind::ParReduce {
                op,
                init,
                var,
                iter,
                body,
                ..
            } => {
                let _ = write!(self.out, "par reduce({}, ", op.as_str());
                self.format_expr(init);
                let _ = write!(self.out, ") for {var} in ");
                self.format_expr_no_block_ambiguity(iter);
                self.out.push(' ');
                self.format_block(body);
            }
            ExprKind::Closure {
                zero_arg_or_or,
                params,
                body,
            } => {
                if *zero_arg_or_or && params.is_empty() {
                    self.out.push_str("|| ");
                } else {
                    self.out.push('|');
                    for (i, p) in params.iter().enumerate() {
                        if i > 0 {
                            self.out.push_str(", ");
                        }
                        self.out.push_str(&p.name);
                    }
                    self.out.push_str("| ");
                }
                self.format_expr(body);
            }
        }
        if need_parens {
            self.out.push(')');
        }
    }

    fn format_args(&mut self, args: &[Arg]) {
        for (i, arg) in args.iter().enumerate() {
            if i > 0 {
                self.out.push_str(", ");
            }
            if let Some(name) = &arg.name {
                let _ = write!(self.out, "{name}: ");
            }
            self.format_expr(&arg.value);
        }
    }

    fn format_str_lit(&mut self, s: &str) {
        self.out.push('"');
        for ch in s.chars() {
            match ch {
                '\n' => self.out.push_str("\\n"),
                '\r' => self.out.push_str("\\r"),
                '\t' => self.out.push_str("\\t"),
                '\\' => self.out.push_str("\\\\"),
                '"' => self.out.push_str("\\\""),
                '\0' => self.out.push_str("\\0"),
                c if c.is_control() => {
                    let _ = write!(self.out, "\\u{{{:x}}}", c as u32);
                }
                c => self.out.push(c),
            }
        }
        self.out.push('"');
    }

    fn format_char_lit(&mut self, c: char) {
        self.out.push('\'');
        match c {
            '\n' => self.out.push_str("\\n"),
            '\r' => self.out.push_str("\\r"),
            '\t' => self.out.push_str("\\t"),
            '\\' => self.out.push_str("\\\\"),
            '\'' => self.out.push_str("\\'"),
            '\0' => self.out.push_str("\\0"),
            ch if ch.is_control() => {
                let _ = write!(self.out, "\\u{{{:x}}}", ch as u32);
            }
            ch => self.out.push(ch),
        }
        self.out.push('\'');
    }
}

fn expr_prec(e: &Expr) -> u8 {
    match &e.kind {
        ExprKind::If { .. }
        | ExprKind::Match { .. }
        | ExprKind::ParReduce { .. }
        | ExprKind::Closure { .. } => 1,
        ExprKind::Range { .. } => 2,
        ExprKind::Binary { op, .. } => bin_prec(*op),
        ExprKind::Cast { .. } => 13,
        ExprKind::Unary { .. } => 14,
        ExprKind::FieldAccess { .. } | ExprKind::Index { .. } | ExprKind::Call { .. } => 15,
        _ => 16,
    }
}

fn bin_prec(op: BinOp) -> u8 {
    match op {
        BinOp::OrOr => 3,
        BinOp::AndAnd => 4,
        BinOp::Eq | BinOp::Neq | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => 5,
        BinOp::BitOr => 6,
        BinOp::BitXor => 7,
        BinOp::BitAnd => 8,
        BinOp::Shl | BinOp::Shr => 9,
        BinOp::Add | BinOp::Sub => 10,
        BinOp::Mul | BinOp::Div | BinOp::Rem | BinOp::MatMul => 11,
    }
}

fn is_nonassoc_cmp(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::Eq | BinOp::Neq | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
    )
}

fn is_assign_lhs_unary(e: &Expr) -> bool {
    !matches!(
        e.kind,
        ExprKind::Binary { .. }
            | ExprKind::Range { .. }
            | ExprKind::Cast { .. }
            | ExprKind::If { .. }
            | ExprKind::Match { .. }
            | ExprKind::ParReduce { .. }
            | ExprKind::Closure { .. }
    )
}

fn ends_with_block(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Block(_) | ExprKind::Region { .. } | ExprKind::Match { .. } | ExprKind::ParReduce { .. } => true,
        ExprKind::If { .. } => true,
        ExprKind::Binary { rhs, .. } => ends_with_block(rhs),
        ExprKind::Range { end, .. } => ends_with_block(end),
        ExprKind::Unary { expr, .. } => ends_with_block(expr),
        ExprKind::Closure { body, .. } => ends_with_block(body),
        _ => false,
    }
}

fn stmt_starts_with_brace(s: &Stmt) -> bool {
    match s {
        Stmt::Tail(ts) => tail_starts_with_brace(ts),
        _ => false,
    }
}

fn tail_starts_with_brace(ts: &TailStmt) -> bool {
    match ts {
        TailStmt::Expr(e) => expr_starts_with_brace(e),
        TailStmt::Assign { lhs, .. } => is_assign_lhs_unary(lhs) && expr_starts_with_brace(lhs),
        _ => false,
    }
}

fn expr_starts_with_brace(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Block(_) => true,
        ExprKind::Cast { expr, .. } => expr_starts_with_brace(expr),
        ExprKind::FieldAccess { target, .. } | ExprKind::Index { target, .. } => {
            expr_starts_with_brace(target)
        }
        ExprKind::Call { callee, .. } => expr_starts_with_brace(callee),
        ExprKind::Binary { op, lhs, .. } => {
            expr_prec(lhs) >= bin_prec(*op) && expr_starts_with_brace(lhs)
        }
        ExprKind::Range { start, .. } => expr_prec(start) >= 3 && expr_starts_with_brace(start),
        _ => false,
    }
}

fn stmt_first_line(s: &Stmt) -> u32 {
    match s {
        Stmt::Tail(t) => tail_first_line(t),
        Stmt::ParBlock { attrs, span, .. }
        | Stmt::ParFor { attrs, span, .. }
        | Stmt::For { attrs, span, .. } => attrs.first().map(|a| a.span.line).unwrap_or(span.line),
        Stmt::While { span, .. } | Stmt::Unsafe { span, .. } => span.line,
    }
}

fn tail_first_line(t: &TailStmt) -> u32 {
    match t {
        TailStmt::Let { attrs, span, .. } => attrs.first().map(|a| a.span.line).unwrap_or(span.line),
        _ => tail_stmt_line(t),
    }
}

fn stmt_line(s: &Stmt) -> u32 {
    match s {
        Stmt::Tail(t) => tail_stmt_line(t),
        Stmt::ParBlock { span, .. }
        | Stmt::ParFor { span, .. }
        | Stmt::For { span, .. }
        | Stmt::While { span, .. }
        | Stmt::Unsafe { span, .. } => span.line,
    }
}

fn tail_stmt_line(t: &TailStmt) -> u32 {
    match t {
        TailStmt::Let { span, .. }
        | TailStmt::Assign { span, .. }
        | TailStmt::Return { span, .. }
        | TailStmt::Break { span, .. }
        | TailStmt::Continue { span, .. }
        | TailStmt::Invariant { span, .. }
        | TailStmt::Assert { span, .. } => span.line,
        TailStmt::Expr(e) => e.span.line,
    }
}

fn expr_max_line(e: &Expr) -> u32 {
    let mut m = e.span.line;
    match &e.kind {
        ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
            m = m.max(blk_end_line_guess(b));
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
                    m = m.max(expr_max_line(cur));
                    break;
                };
                m = m
                    .max(cur.span.line)
                    .max(expr_max_line(cond))
                    .max(blk_end_line_guess(then_block));
                match else_branch {
                    Some(ElseBranch::Block(b)) => {
                        m = m.max(blk_end_line_guess(b));
                        break;
                    }
                    Some(ElseBranch::If(e2)) => {
                        cur = e2;
                    }
                    None => break,
                }
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            m = m.max(expr_max_line(scrutinee));
            for a in arms {
                m = m.max(a.span.line).max(expr_max_line(&a.body));
            }
        }
        ExprKind::ParReduce { init, iter, body, .. } => {
            m = m
                .max(expr_max_line(init))
                .max(expr_max_line(iter))
                .max(blk_end_line_guess(body));
        }
        ExprKind::Closure { body, .. } => m = m.max(expr_max_line(body)),
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Range { start: lhs, end: rhs, .. } => {
            m = m.max(expr_max_line(lhs)).max(expr_max_line(rhs));
        }
        ExprKind::Unary { expr, .. } | ExprKind::Cast { expr, .. } | ExprKind::FieldAccess { target: expr, .. } => {
            m = m.max(expr_max_line(expr));
        }
        ExprKind::Call { callee, args, .. } => {
            m = m.max(expr_max_line(callee));
            for a in args {
                m = m.max(expr_max_line(&a.value));
            }
        }
        ExprKind::Index { target, indices } => {
            m = m.max(expr_max_line(target));
            for i in indices {
                m = m.max(expr_max_line(i));
            }
        }
        ExprKind::Tuple(es) | ExprKind::Array(es) => {
            for e2 in es {
                m = m.max(expr_max_line(e2));
            }
        }
        _ => {}
    }
    m
}

fn stmt_max_line(s: &Stmt) -> u32 {
    match s {
        Stmt::Tail(t) => tail_max_line(t),
        Stmt::ParBlock { body, span, .. }
        | Stmt::ParFor { body, span, .. }
        | Stmt::For { body, span, .. }
        | Stmt::While { body, span, .. }
        | Stmt::Unsafe { body, span, .. } => span.line.max(blk_end_line_guess(body)),
    }
}

fn tail_max_line(t: &TailStmt) -> u32 {
    match t {
        TailStmt::Let { span, init, .. } => span.line.max(expr_max_line(init)),
        TailStmt::Assign { span, lhs, rhs, .. } => {
            span.line.max(expr_max_line(lhs)).max(expr_max_line(rhs))
        }
        TailStmt::Return { span, value, .. } | TailStmt::Break { span, value, .. } => {
            value.as_ref().map(|v| span.line.max(expr_max_line(v))).unwrap_or(span.line)
        }
        TailStmt::Invariant { span, cond, .. } | TailStmt::Assert { span, cond, .. } => {
            span.line.max(expr_max_line(cond))
        }
        TailStmt::Continue { span, .. } => span.line,
        TailStmt::Expr(e) => expr_max_line(e),
    }
}

fn blk_end_line_guess(blk: &Block) -> u32 {
    let mut max_line = blk.span.line;
    for s in &blk.stmts {
        max_line = max_line.max(stmt_max_line(s));
    }
    if let Some(t) = &blk.tail {
        max_line = max_line.max(tail_max_line(t));
    }
    max_line.saturating_add(1)
}
