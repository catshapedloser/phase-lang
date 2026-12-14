use std::collections::HashSet;

use phase_ast::*;
use phase_lexer::{Span, Token, TokenKind};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[error("[{code}] {message} at {line}:{col}", line = span.line, col = span.col)]
pub struct ParseDiag {
    pub code: String,
    pub message: String,
    pub span: Span,
}

pub fn parse_program(tokens: &[Token]) -> Result<Program, Vec<ParseDiag>> {
    let mut parser = Parser::new(tokens);
    let mut prog = parser.parse_program();
    if parser.diags.is_empty() {
        renumber_preorder(&mut prog);
        Ok(prog)
    } else {
        Err(parser.diags)
    }
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    pending_gt: Option<Span>,
    next_id: u32,
    diags: Vec<ParseDiag>,
    paren_wrapped_exprs: HashSet<NodeId>,
}

impl<'a> Parser<'a> {
    fn new(tokens: &'a [Token]) -> Self {
        Self {
            tokens,
            pos: 0,
            pending_gt: None,
            next_id: 0,
            diags: Vec::new(),
            paren_wrapped_exprs: HashSet::new(),
        }
    }

    fn alloc_id(&mut self) -> NodeId {
        let id = NodeId(self.next_id);
        self.next_id += 1;
        id
    }

    fn eof_span(&self) -> Span {
        self.tokens
            .last()
            .map(|t| Span::new(t.span.file_id, t.span.end, t.span.end, t.span.line, t.span.col))
            .unwrap_or_default()
    }

    fn cur_span(&self) -> Span {
        if let Some(s) = self.pending_gt {
            return s;
        }
        self.tokens
            .get(self.pos)
            .map(|t| t.span)
            .unwrap_or_else(|| self.eof_span())
    }

    fn prev_span(&self) -> Span {
        if self.pos > 0 {
            self.tokens[self.pos - 1].span
        } else {
            self.cur_span()
        }
    }

    fn at_eof(&self) -> bool {
        self.pending_gt.is_none() && self.pos >= self.tokens.len()
    }

    fn peek(&self) -> Option<&TokenKind> {
        if self.pending_gt.is_some() {
            return Some(&TokenKind::Gt);
        }
        self.tokens.get(self.pos).map(|t| &t.kind)
    }

    fn peek_at(&self, offset: usize) -> Option<&TokenKind> {
        if self.pending_gt.is_some() {
            if offset == 0 {
                return Some(&TokenKind::Gt);
            }
            return self.tokens.get(self.pos + offset - 1).map(|t| &t.kind);
        }
        self.tokens.get(self.pos + offset).map(|t| &t.kind)
    }

    fn is_kind(&self, expected: &TokenKind) -> bool {
        self.peek() == Some(expected)
    }

    fn advance(&mut self) -> Option<Token> {
        if let Some(s) = self.pending_gt.take() {
            return Some(Token {
                kind: TokenKind::Gt,
                span: s,
                lexeme: ">".to_string(),
                is_auto_semi: false,
            });
        }
        let tok = self.tokens.get(self.pos).cloned()?;
        self.pos += 1;
        Some(tok)
    }

    fn eat(&mut self, kind: &TokenKind) -> Option<Span> {
        if self.is_kind(kind) {
            self.advance().map(|t| t.span)
        } else {
            None
        }
    }

    fn err(&mut self, code: &str, message: impl Into<String>, span: Span) {
        self.diags.push(ParseDiag {
            code: code.to_string(),
            message: message.into(),
            span,
        });
    }

    fn expect(&mut self, kind: &TokenKind, expected_desc: &str) -> Result<Span, ()> {
        if self.is_kind(kind) {
            Ok(self.advance().expect("checked").span)
        } else {
            let found = self
                .peek()
                .map(|k| format!("{k:?}"))
                .unwrap_or_else(|| "EOF".to_string());
            self.err(
                "E_PARSE_UNEXPECTED",
                format!("expected {expected_desc}, found {found}"),
                self.cur_span(),
            );
            Err(())
        }
    }

    fn expect_gt(&mut self) -> Result<Span, ()> {
        if let Some(s) = self.pending_gt.take() {
            return Ok(s);
        }
        match self.peek() {
            Some(TokenKind::Gt) => Ok(self.advance().expect("checked").span),
            Some(TokenKind::RShift) => {
                let tok = self.advance().expect("checked");
                let first = Span::new(
                    tok.span.file_id,
                    tok.span.start,
                    tok.span.start + 1,
                    tok.span.line,
                    tok.span.col,
                );
                let second = Span::new(
                    tok.span.file_id,
                    tok.span.start + 1,
                    tok.span.end,
                    tok.span.line,
                    tok.span.col + 1,
                );
                self.pending_gt = Some(second);
                Ok(first)
            }
            other => {
                let found = other
                    .map(|k| format!("{k:?}"))
                    .unwrap_or_else(|| "EOF".to_string());
                self.err(
                    "E_PARSE_UNEXPECTED",
                    format!("expected '>', found {found}"),
                    self.cur_span(),
                );
                Err(())
            }
        }
    }

    fn expect_ident(&mut self) -> Result<(String, Span), ()> {
        match self.peek().cloned() {
            Some(TokenKind::Ident(name)) => {
                let tok = self.advance().expect("checked");
                Ok((name, tok.span))
            }
            other => {
                let found = other
                    .map(|k| format!("{k:?}"))
                    .unwrap_or_else(|| "EOF".to_string());
                self.err(
                    "E_PARSE_IDENT",
                    format!("expected identifier, found {found}"),
                    self.cur_span(),
                );
                Err(())
            }
        }
    }

    fn sync_top_level(&mut self) {
        self.pending_gt = None;
        while !self.at_eof() {
            if self.eat(&TokenKind::Semi).is_some() {
                return;
            }
            if matches!(
                self.peek(),
                Some(
                    TokenKind::Hash
                        | TokenKind::KwPub
                        | TokenKind::KwMod
                        | TokenKind::KwUse
                        | TokenKind::KwConst
                        | TokenKind::KwType
                        | TokenKind::KwStruct
                        | TokenKind::KwSoa
                        | TokenKind::KwEnum
                        | TokenKind::KwFn
                        | TokenKind::KwQkernel
                        | TokenKind::KwExtern
                        | TokenKind::KwLin
                        | TokenKind::KwAff
                        | TokenKind::KwCopy
                )
            ) {
                return;
            }
            self.advance();
        }
    }

    fn sync_block_stmt(&mut self) {
        self.pending_gt = None;
        while !self.at_eof() {
            if self.eat(&TokenKind::Semi).is_some() {
                return;
            }
            if matches!(self.peek(), Some(TokenKind::RBrace)) {
                return;
            }
            self.advance();
        }
    }

    fn parse_program(&mut self) -> Program {
        let id = self.alloc_id();
        let start_span = self.cur_span();
        let mut items = Vec::new();
        while !self.at_eof() {
            while self.eat(&TokenKind::Semi).is_some() {}
            if self.at_eof() {
                break;
            }
            match self.parse_item() {
                Ok(item) => items.push(item),
                Err(()) => self.sync_top_level(),
            }
        }
        let end_span = items
            .last()
            .map(|i| i.span)
            .unwrap_or(start_span);
        Program {
            id,
            span: start_span.merge(end_span),
            items,
        }
    }

    fn parse_opt_attrs(&mut self) -> Result<Vec<Attr>, ()> {
        let mut attrs = Vec::new();
        while self.is_kind(&TokenKind::Hash) {
            attrs.push(self.parse_attr()?);
        }
        Ok(attrs)
    }

    fn parse_attr(&mut self) -> Result<Attr, ()> {
        let id = self.alloc_id();
        let start = self.expect(&TokenKind::Hash, "'#'")?;
        let (name, name_span) = if let Some(sp) = self.eat(&TokenKind::KwMps) {
            ("mps".to_string(), sp)
        } else if let Some(sp) = self.eat(&TokenKind::KwSoa) {
            ("soa".to_string(), sp)
        } else {
            self.expect_ident()?
        };
        let mut end = name_span;
        let args = if self.eat(&TokenKind::LParen).is_some() {
            if self.is_kind(&TokenKind::RParen) {
                self.err(
                    "E_PARSE_ATTR",
                    "attribute argument list `()` cannot be empty",
                    self.cur_span(),
                );
                return Err(());
            }
            let args = self.parse_arg_list()?;
            end = self.expect(&TokenKind::RParen, "')'")?;
            args
        } else {
            Vec::new()
        };
        Ok(Attr {
            id,
            span: start.merge(end),
            name,
            args,
        })
    }

    fn parse_opt_mode(&mut self) -> Option<Mode> {
        match self.peek() {
            Some(TokenKind::KwLin) => {
                self.advance();
                Some(Mode::Lin)
            }
            Some(TokenKind::KwAff) => {
                self.advance();
                Some(Mode::Aff)
            }
            Some(TokenKind::KwCopy) => {
                self.advance();
                Some(Mode::Copy)
            }
            _ => None,
        }
    }

    fn parse_item(&mut self) -> Result<Item, ()> {
        let id = self.alloc_id();
        let start = self.cur_span();
        let attrs = self.parse_opt_attrs()?;
        let is_pub = self.eat(&TokenKind::KwPub).is_some();

        let body = match self.peek() {
            Some(TokenKind::KwMod) => {
                self.advance();
                let (name, _) = self.expect_ident()?;
                self.expect(&TokenKind::Semi, "';'")?;
                ItemBody::Mod { name }
            }
            Some(TokenKind::KwUse) => {
                self.advance();
                let up = self.parse_use_path()?;
                self.expect(&TokenKind::Semi, "';'")?;
                ItemBody::Use(up)
            }
            Some(TokenKind::KwConst) => {
                self.advance();
                let (name, _) = self.expect_ident()?;
                self.expect(&TokenKind::Colon, "':'")?;
                let ty = self.parse_type()?;
                self.expect(&TokenKind::Eq, "'='")?;
                let value = self.parse_expr()?;
                self.expect(&TokenKind::Semi, "';'")?;
                ItemBody::Const { name, ty, value }
            }
            Some(TokenKind::KwType) => {
                self.advance();
                let (name, _) = self.expect_ident()?;
                let type_params = self.parse_opt_type_params()?;
                self.expect(&TokenKind::Eq, "'='")?;
                let ty = self.parse_type()?;
                self.expect(&TokenKind::Semi, "';'")?;
                ItemBody::TypeAlias {
                    name,
                    type_params,
                    ty,
                }
            }
            Some(TokenKind::KwFn) => ItemBody::Fn(self.parse_fn_decl()?),
            Some(TokenKind::KwQkernel) => ItemBody::QKernel(self.parse_qkernel_decl()?),
            Some(TokenKind::KwExtern) => ItemBody::Extern(self.parse_extern_decl()?),
            Some(
                TokenKind::KwLin
                | TokenKind::KwAff
                | TokenKind::KwCopy
                | TokenKind::KwStruct
                | TokenKind::KwSoa
                | TokenKind::KwEnum,
            ) => {
                let mode = self.parse_opt_mode();
                match self.peek() {
                    Some(TokenKind::KwStruct) => {
                        self.advance();
                        let (name, _) = self.expect_ident()?;
                        let type_params = self.parse_opt_type_params()?;
                        self.expect(&TokenKind::LBrace, "'{'")?;
                        let fields = self.parse_opt_fields()?;
                        self.expect(&TokenKind::RBrace, "'}'")?;
                        ItemBody::Struct(StructDecl {
                            mode,
                            name,
                            type_params,
                            fields,
                        })
                    }
                    Some(TokenKind::KwSoa) => {
                        self.advance();
                        self.expect(&TokenKind::KwTable, "'table'")?;
                        let (name, _) = self.expect_ident()?;
                        let type_params = self.parse_opt_type_params()?;
                        self.expect(&TokenKind::LBrace, "'{'")?;
                        let fields = self.parse_opt_soa_fields()?;
                        self.expect(&TokenKind::RBrace, "'}'")?;
                        ItemBody::SoaTable(SoaTableDecl {
                            mode,
                            name,
                            type_params,
                            fields,
                        })
                    }
                    Some(TokenKind::KwEnum) => {
                        self.advance();
                        let (name, _) = self.expect_ident()?;
                        let type_params = self.parse_opt_type_params()?;
                        self.expect(&TokenKind::LBrace, "'{'")?;
                        let variants = self.parse_opt_variants()?;
                        self.expect(&TokenKind::RBrace, "'}'")?;
                        ItemBody::Enum(EnumDecl {
                            mode,
                            name,
                            type_params,
                            variants,
                        })
                    }
                    _ => {
                        self.err(
                            "E_PARSE_ITEM",
                            "expected 'struct', 'soa table', or 'enum' after mode qualifier",
                            self.cur_span(),
                        );
                        return Err(());
                    }
                }
            }
            _ => {
                let found = self
                    .peek()
                    .map(|k| format!("{k:?}"))
                    .unwrap_or_else(|| "EOF".to_string());
                self.err(
                    "E_PARSE_ITEM",
                    format!("expected top-level item, found {found}"),
                    self.cur_span(),
                );
                return Err(());
            }
        };

        let end = self.prev_span();
        Ok(Item {
            id,
            span: start.merge(end),
            attrs,
            is_pub,
            body,
        })
    }

    fn parse_path(&mut self) -> Result<Path, ()> {
        let (first, start) = self.expect_ident()?;
        let mut segments = vec![first];
        let mut end = start;
        while self.eat(&TokenKind::ColonColon).is_some() {
            let (seg, s) = self.expect_ident()?;
            segments.push(seg);
            end = s;
        }
        Ok(Path {
            span: start.merge(end),
            segments,
        })
    }

    fn parse_use_path(&mut self) -> Result<UsePath, ()> {
        let (first, start) = self.expect_ident()?;
        let mut segments = vec![first];
        let mut end = start;
        let mut group = None;
        while self.eat(&TokenKind::ColonColon).is_some() {
            if self.eat(&TokenKind::LBrace).is_some() {
                let list = self.parse_ident_list()?;
                end = self.expect(&TokenKind::RBrace, "'}'")?;
                group = Some(list);
                break;
            } else {
                let (seg, s) = self.expect_ident()?;
                segments.push(seg);
                end = s;
            }
        }
        Ok(UsePath {
            path: Path {
                span: start.merge(end),
                segments,
            },
            group,
        })
    }

    fn parse_ident_list(&mut self) -> Result<Vec<String>, ()> {
        let (first, _) = self.expect_ident()?;
        let mut list = vec![first];
        while self.eat(&TokenKind::Comma).is_some() {
            let (next, _) = self.expect_ident()?;
            list.push(next);
        }
        Ok(list)
    }

    fn parse_opt_type_params(&mut self) -> Result<Vec<TypeParam>, ()> {
        if self.eat(&TokenKind::Lt).is_none() {
            return Ok(Vec::new());
        }
        let mut params = vec![self.parse_type_param()?];
        while self.eat(&TokenKind::Comma).is_some() {
            params.push(self.parse_type_param()?);
        }
        self.expect_gt()?;
        Ok(params)
    }

    fn parse_type_param(&mut self) -> Result<TypeParam, ()> {
        let id = self.alloc_id();
        let start = self.cur_span();
        if self.eat(&TokenKind::At).is_some() {
            let (name, end) = self.expect_ident()?;
            return Ok(TypeParam {
                id,
                span: start.merge(end),
                kind: TypeParamKind::Region { name },
            });
        }
        let mode = self.parse_opt_mode();
        let (name, mut end) = self.expect_ident()?;
        let bound = if self.eat(&TokenKind::Colon).is_some() {
            let (b, b_span) = self.expect_ident()?;
            end = b_span;
            Some(b)
        } else {
            None
        };
        Ok(TypeParam {
            id,
            span: start.merge(end),
            kind: TypeParamKind::Type { mode, name, bound },
        })
    }

    fn eat_sep(&mut self) -> bool {
        self.eat(&TokenKind::Comma).is_some() || self.eat(&TokenKind::Semi).is_some()
    }

    fn parse_opt_fields(&mut self) -> Result<Vec<FieldDecl>, ()> {
        let mut fields = Vec::new();
        while !self.is_kind(&TokenKind::RBrace) && !self.at_eof() {
            fields.push(self.parse_field()?);
            if !self.eat_sep() {
                break;
            }
        }
        Ok(fields)
    }

    fn parse_field(&mut self) -> Result<FieldDecl, ()> {
        let id = self.alloc_id();
        let start = self.cur_span();
        let attrs = self.parse_opt_attrs()?;
        let is_pub = self.eat(&TokenKind::KwPub).is_some();
        let (name, _) = self.expect_ident()?;
        self.expect(&TokenKind::Colon, "':'")?;
        let ty = self.parse_type()?;
        let span = start.merge(ty.span);
        Ok(FieldDecl {
            id,
            span,
            attrs,
            is_pub,
            name,
            ty,
        })
    }

    fn parse_opt_soa_fields(&mut self) -> Result<Vec<SoaFieldDecl>, ()> {
        let mut fields = Vec::new();
        while !self.is_kind(&TokenKind::RBrace) && !self.at_eof() {
            fields.push(self.parse_soa_field()?);
            if !self.eat_sep() {
                break;
            }
        }
        Ok(fields)
    }

    fn parse_soa_field(&mut self) -> Result<SoaFieldDecl, ()> {
        let id = self.alloc_id();
        let start = self.cur_span();
        let is_cold = if self.eat(&TokenKind::At).is_some() {
            let (tag, tag_span) = self.expect_ident()?;
            match tag.as_str() {
                "cold" => true,
                "hot" => false,
                other => {
                    self.err(
                        "E_PARSE_SOA_LOCALITY",
                        format!("unknown soa column locality `@{other}` (expected `@cold` or `@hot`)"),
                        tag_span,
                    );
                    return Err(());
                }
            }
        } else {
            false
        };
        let is_pub = self.eat(&TokenKind::KwPub).is_some();
        let (name, _) = self.expect_ident()?;
        self.expect(&TokenKind::Colon, "':'")?;
        let ty = self.parse_type()?;
        let span = start.merge(ty.span);
        Ok(SoaFieldDecl {
            id,
            span,
            is_cold,
            is_pub,
            name,
            ty,
        })
    }

    fn parse_opt_variants(&mut self) -> Result<Vec<VariantDecl>, ()> {
        let mut variants = Vec::new();
        while !self.is_kind(&TokenKind::RBrace) && !self.at_eof() {
            variants.push(self.parse_variant()?);
            if !self.eat_sep() {
                break;
            }
        }
        Ok(variants)
    }

    fn parse_variant(&mut self) -> Result<VariantDecl, ()> {
        let id = self.alloc_id();
        let (name, start) = self.expect_ident()?;
        let mut end = start;
        let payload = if self.eat(&TokenKind::LParen).is_some() {
            let types = self.parse_type_list()?;
            end = self.expect(&TokenKind::RParen, "')'")?;
            types
        } else {
            Vec::new()
        };
        Ok(VariantDecl {
            id,
            span: start.merge(end),
            name,
            payload,
        })
    }

    fn parse_extern_decl(&mut self) -> Result<ExternDecl, ()> {
        self.expect(&TokenKind::KwExtern, "'extern'")?;
        let abi = match self.peek().cloned() {
            Some(TokenKind::StrLit(s)) => {
                self.advance();
                s
            }
            _ => {
                self.err("E_PARSE_EXTERN", "expected ABI string literal", self.cur_span());
                return Err(());
            }
        };
        if self.eat(&TokenKind::LBrace).is_some() {
            let mut sigs = Vec::new();
            while !self.is_kind(&TokenKind::RBrace) && !self.at_eof() {
                while self.eat(&TokenKind::Semi).is_some() {}
                if self.is_kind(&TokenKind::RBrace) {
                    break;
                }
                sigs.push(self.parse_fn_sig()?);
                self.expect(&TokenKind::Semi, "';'")?;
            }
            self.expect(&TokenKind::RBrace, "'}'")?;
            Ok(ExternDecl {
                abi,
                is_braced: true,
                sigs,
            })
        } else {
            let sig = self.parse_fn_sig()?;
            self.expect(&TokenKind::Semi, "';'")?;
            Ok(ExternDecl {
                abi,
                is_braced: false,
                sigs: vec![sig],
            })
        }
    }

    fn parse_fn_decl(&mut self) -> Result<FnDecl, ()> {
        let sig = self.parse_fn_sig()?;
        let contracts = self.parse_opt_contracts()?;
        let body = self.parse_block()?;
        Ok(FnDecl {
            sig,
            contracts,
            body,
        })
    }

    fn parse_fn_sig(&mut self) -> Result<FnSig, ()> {
        let id = self.alloc_id();
        let start = self.expect(&TokenKind::KwFn, "'fn'")?;
        let (name, _) = self.expect_ident()?;
        let type_params = self.parse_opt_type_params()?;
        self.expect(&TokenKind::LParen, "'('")?;
        let params = self.parse_opt_params()?;
        let mut end = self.expect(&TokenKind::RParen, "')'")?;
        let in_region = if self.eat(&TokenKind::KwIn).is_some() {
            let (r, rs) = self.expect_ident()?;
            end = rs;
            Some(r)
        } else {
            None
        };
        let ret_type = if self.eat(&TokenKind::Arrow).is_some() {
            let t = self.parse_type()?;
            end = t.span;
            Some(t)
        } else {
            None
        };
        Ok(FnSig {
            id,
            span: start.merge(end),
            name,
            type_params,
            params,
            in_region,
            ret_type,
        })
    }

    fn parse_qkernel_decl(&mut self) -> Result<QKernelDecl, ()> {
        let id = self.alloc_id();
        let start = self.expect(&TokenKind::KwQkernel, "'qkernel'")?;
        let (name, _) = self.expect_ident()?;
        self.expect(&TokenKind::LParen, "'('")?;
        let params = self.parse_opt_params()?;
        self.expect(&TokenKind::RParen, "')'")?;
        let ret_type = if self.eat(&TokenKind::Arrow).is_some() {
            Some(self.parse_type()?)
        } else {
            None
        };
        let contracts = self.parse_opt_contracts()?;
        let body = self.parse_block()?;
        let span = start.merge(body.span);
        Ok(QKernelDecl {
            id,
            span,
            name,
            params,
            ret_type,
            contracts,
            body,
        })
    }

    fn parse_opt_params(&mut self) -> Result<Vec<Param>, ()> {
        let mut params = Vec::new();
        while !self.is_kind(&TokenKind::RParen) && !self.at_eof() {
            params.push(self.parse_param()?);
            if self.eat(&TokenKind::Comma).is_none() {
                break;
            }
        }
        Ok(params)
    }

    fn parse_param(&mut self) -> Result<Param, ()> {
        let id = self.alloc_id();
        let start = self.cur_span();
        let is_mut = self.eat(&TokenKind::KwMut).is_some();
        let (name, _) = self.expect_ident()?;
        self.expect(&TokenKind::Colon, "':'")?;
        let ty = self.parse_type()?;
        let span = start.merge(ty.span);
        Ok(Param {
            id,
            span,
            is_mut,
            name,
            ty,
        })
    }

    fn parse_opt_contracts(&mut self) -> Result<Vec<ContractClause>, ()> {
        let mut clauses = Vec::new();
        loop {
            let kind = match self.peek() {
                Some(TokenKind::KwRequires) => ContractKind::Requires,
                Some(TokenKind::KwEnsures) => ContractKind::Ensures,
                _ => break,
            };
            let id = self.alloc_id();
            let start = self.advance().expect("checked").span;
            let expr = self.parse_expr()?;
            let span = start.merge(expr.span);
            clauses.push(ContractClause {
                id,
                span,
                kind,
                expr,
            });
        }
        Ok(clauses)
    }

    fn parse_opt_region_tag(&mut self) -> Result<Option<(String, Span)>, ()> {
        if self.eat(&TokenKind::At).is_some() {
            let (name, span) = self.expect_ident()?;
            Ok(Some((name, span)))
        } else {
            Ok(None)
        }
    }

    fn parse_type(&mut self) -> Result<TypeExpr, ()> {
        let id = self.alloc_id();
        let start = self.cur_span();
        let mode = self.parse_opt_mode();
        let (base, mut end) = self.parse_base_type()?;
        let region = if let Some((r, r_span)) = self.parse_opt_region_tag()? {
            end = r_span;
            Some(r)
        } else {
            None
        };
        Ok(TypeExpr {
            id,
            span: start.merge(end),
            mode,
            base,
            region,
        })
    }

    fn parse_inner_type(&mut self) -> Result<TypeExpr, ()> {
        let id = self.alloc_id();
        let start = self.cur_span();
        let mode = self.parse_opt_mode();
        let (base, end) = self.parse_base_type()?;
        Ok(TypeExpr {
            id,
            span: start.merge(end),
            mode,
            base,
            region: None,
        })
    }

    fn parse_base_type(&mut self) -> Result<(BaseType, Span), ()> {
        if self.eat(&TokenKind::LBracket).is_some() {
            let start = self.prev_span();
            let elem = self.parse_type()?;
            self.expect(&TokenKind::Semi, "';'")?;
            let len = self.parse_expr()?;
            let end = self.expect(&TokenKind::RBracket, "']'")?;
            return Ok((
                BaseType::Array {
                    elem: Box::new(elem),
                    len: Box::new(len),
                },
                start.merge(end),
            ));
        }
        self.parse_non_bracket_base_type()
    }

    fn parse_non_bracket_base_type(&mut self) -> Result<(BaseType, Span), ()> {
        let start = self.cur_span();
        match self.peek() {
            Some(TokenKind::KwQbit) => {
                let s = self.advance().expect("checked").span;
                Ok((BaseType::QBit, s))
            }
            Some(TokenKind::KwQreg) => {
                self.advance();
                self.expect(&TokenKind::Lt, "'<'")?;
                let dim = self.parse_const_dim()?;
                let end = self.expect_gt()?;
                Ok((BaseType::QReg { dim }, start.merge(end)))
            }
            Some(TokenKind::KwTensor) => {
                self.advance();
                self.expect(&TokenKind::Lt, "'<'")?;
                let elem = self.parse_type()?;
                self.expect_gt()?;
                self.expect(&TokenKind::LBracket, "'['")?;
                let dims = self.parse_expr_list()?;
                let end = self.expect(&TokenKind::RBracket, "']'")?;
                Ok((
                    BaseType::Tensor {
                        elem: Box::new(elem),
                        dims,
                    },
                    start.merge(end),
                ))
            }
            Some(TokenKind::KwMps) => {
                self.advance();
                self.expect(&TokenKind::Lt, "'<'")?;
                let elem = self.parse_type()?;
                self.expect_gt()?;
                self.expect(&TokenKind::LBracket, "'['")?;
                let length = self.parse_expr()?;
                self.expect(&TokenKind::Semi, "';'")?;
                let chi = self.parse_expr()?;
                let end = self.expect(&TokenKind::RBracket, "']'")?;
                Ok((
                    BaseType::Mps {
                        elem: Box::new(elem),
                        length: Box::new(length),
                        chi: Box::new(chi),
                    },
                    start.merge(end),
                ))
            }
            Some(TokenKind::Amp) => {
                self.advance();
                let is_mut = self.eat(&TokenKind::KwMut).is_some();
                let (inner, end) = self.parse_ref_inner()?;
                Ok((
                    BaseType::Ref {
                        is_mut,
                        inner: Box::new(inner),
                    },
                    start.merge(end),
                ))
            }
            Some(TokenKind::Star) => {
                self.advance();
                let is_mut = self.eat(&TokenKind::KwMut).is_some();
                let inner = self.parse_inner_type()?;
                let end = inner.span;
                Ok((
                    BaseType::Ptr {
                        is_mut,
                        inner: Box::new(inner),
                    },
                    start.merge(end),
                ))
            }
            Some(TokenKind::LParen) => {
                self.advance();
                if let Some(end) = self.eat(&TokenKind::RParen) {
                    return Ok((BaseType::Unit, start.merge(end)));
                }
                let types = self.parse_type_list()?;
                let end = self.expect(&TokenKind::RParen, "')'")?;
                Ok((BaseType::Tuple(types), start.merge(end)))
            }
            Some(TokenKind::KwFn) => {
                self.advance();
                let region = self.parse_opt_region_tag()?.map(|(r, _)| r);
                self.expect(&TokenKind::LParen, "'('")?;
                let params = if self.is_kind(&TokenKind::RParen) {
                    Vec::new()
                } else {
                    self.parse_type_list()?
                };
                let mut end = self.expect(&TokenKind::RParen, "')'")?;
                let ret = if self.eat(&TokenKind::Arrow).is_some() {
                    let r = self.parse_inner_type()?;
                    end = r.span;
                    Some(Box::new(r))
                } else {
                    None
                };
                Ok((
                    BaseType::Fn {
                        region,
                        params,
                        ret,
                    },
                    start.merge(end),
                ))
            }
            Some(TokenKind::Ident(_)) => {
                let path = self.parse_path()?;
                let mut end = path.span;
                let type_args = if self.eat(&TokenKind::Lt).is_some() {
                    let args = self.parse_type_list()?;
                    end = self.expect_gt()?;
                    args
                } else {
                    Vec::new()
                };
                Ok((
                    BaseType::Named { path, type_args },
                    start.merge(end),
                ))
            }
            other => {
                let found = other
                    .map(|k| format!("{k:?}"))
                    .unwrap_or_else(|| "EOF".to_string());
                self.err(
                    "E_PARSE_TYPE",
                    format!("expected type, found {found}"),
                    self.cur_span(),
                );
                Err(())
            }
        }
    }

    fn parse_ref_inner(&mut self) -> Result<(RefInner, Span), ()> {
        if self.eat(&TokenKind::LBracket).is_some() {
            let start = self.prev_span();
            let elem = self.parse_type()?;
            let len = if self.eat(&TokenKind::Semi).is_some() {
                Some(Box::new(self.parse_expr()?))
            } else {
                None
            };
            let end = self.expect(&TokenKind::RBracket, "']'")?;
            Ok((
                RefInner::Slice {
                    elem: Box::new(elem),
                    len,
                },
                start.merge(end),
            ))
        } else {
            let id = self.alloc_id();
            let start = self.cur_span();
            let mode = self.parse_opt_mode();
            let (base, end) = self.parse_non_bracket_base_type()?;
            let ty = TypeExpr {
                id,
                span: start.merge(end),
                mode,
                base,
                region: None,
            };
            Ok((RefInner::Type(Box::new(ty)), start.merge(end)))
        }
    }

    fn parse_const_dim(&mut self) -> Result<ConstDim, ()> {
        match self.peek().cloned() {
            Some(TokenKind::IntLit { value, suffix, raw }) => {
                let span = self.advance().expect("checked").span;
                Ok(ConstDim::Int {
                    value,
                    suffix,
                    raw,
                    span,
                })
            }
            Some(TokenKind::Ident(name)) => {
                let span = self.advance().expect("checked").span;
                Ok(ConstDim::Ident { name, span })
            }
            Some(TokenKind::LParen) => {
                self.advance();
                let expr = self.parse_expr()?;
                self.expect(&TokenKind::RParen, "')'")?;
                Ok(ConstDim::Expr(Box::new(expr)))
            }
            other => {
                let found = other
                    .map(|k| format!("{k:?}"))
                    .unwrap_or_else(|| "EOF".to_string());
                self.err(
                    "E_PARSE_DIM",
                    format!("expected constant dimension, found {found}"),
                    self.cur_span(),
                );
                Err(())
            }
        }
    }

    fn parse_type_list(&mut self) -> Result<Vec<TypeExpr>, ()> {
        let mut types = vec![self.parse_type()?];
        while self.eat(&TokenKind::Comma).is_some() {
            types.push(self.parse_type()?);
        }
        Ok(types)
    }

    fn parse_cast_type(&mut self) -> Result<CastType, ()> {
        if self.eat(&TokenKind::Star).is_some() {
            let is_mut = self.eat(&TokenKind::KwMut).is_some();
            let inner = self.parse_cast_type()?;
            Ok(CastType::Ptr {
                is_mut,
                inner: Box::new(inner),
            })
        } else if self.eat(&TokenKind::LParen).is_some() {
            let ty = self.parse_type()?;
            self.expect(&TokenKind::RParen, "')'")?;
            Ok(CastType::Paren(Box::new(ty)))
        } else {
            let path = self.parse_path()?;
            Ok(CastType::Path(path))
        }
    }

    fn parse_block(&mut self) -> Result<Block, ()> {
        let id = self.alloc_id();
        let start = self.expect(&TokenKind::LBrace, "'{'")?;
        let mut stmts = Vec::new();
        let mut tail = None;

        while !self.is_kind(&TokenKind::RBrace) && !self.at_eof() {
            if self.eat(&TokenKind::Semi).is_some() {
                continue;
            }
            match self.parse_block_item() {
                Ok(BlockItem::Stmt(s)) => stmts.push(s),
                Ok(BlockItem::Tail(ts)) => {
                    tail = Some(Box::new(ts));
                    break;
                }
                Err(()) => self.sync_block_stmt(),
            }
        }

        let end = self.expect(&TokenKind::RBrace, "'}'")?;
        Ok(Block {
            id,
            span: start.merge(end),
            stmts,
            tail,
        })
    }

    fn parse_block_item(&mut self) -> Result<BlockItem, ()> {
        let attrs = self.parse_opt_attrs()?;
        if !attrs.is_empty() {
            return match self.peek() {
                Some(TokenKind::KwPar | TokenKind::KwFor) => {
                    Ok(BlockItem::Stmt(self.parse_loop_or_par_stmt(attrs)?))
                }
                Some(TokenKind::KwLet) => {
                    let ts = self.parse_let_tail(attrs)?;
                    self.finish_tail_stmt(ts)
                }
                _ => {
                    self.err(
                        "E_PARSE_STMT",
                        "expected 'let', 'par', or 'for' after attribute inside block",
                        self.cur_span(),
                    );
                    Err(())
                }
            };
        }

        match self.peek() {
            Some(TokenKind::KwPar) => {
                if self.peek_at(1) == Some(&TokenKind::KwReduce) {
                    let ts = self.parse_tail_stmt()?;
                    self.finish_tail_stmt(ts)
                } else {
                    Ok(BlockItem::Stmt(self.parse_loop_or_par_stmt(Vec::new())?))
                }
            }
            Some(TokenKind::KwFor) => {
                Ok(BlockItem::Stmt(self.parse_loop_or_par_stmt(Vec::new())?))
            }
            Some(TokenKind::KwWhile) => {
                let id = self.alloc_id();
                let start = self.advance().expect("checked").span;
                let cond = self.parse_expr()?;
                let body = self.parse_block()?;
                let span = start.merge(body.span);
                Ok(BlockItem::Stmt(Stmt::While {
                    id,
                    span,
                    cond,
                    body,
                }))
            }
            Some(TokenKind::KwUnsafe) => {
                let id = self.alloc_id();
                let start = self.advance().expect("checked").span;
                let body = self.parse_block()?;
                let span = start.merge(body.span);
                Ok(BlockItem::Stmt(Stmt::Unsafe { id, span, body }))
            }
            _ => {
                let ts = self.parse_tail_stmt()?;
                self.finish_tail_stmt(ts)
            }
        }
    }

    fn finish_tail_stmt(&mut self, ts: TailStmt) -> Result<BlockItem, ()> {
        if self.eat(&TokenKind::Semi).is_some() {
            Ok(BlockItem::Stmt(Stmt::Tail(ts)))
        } else if self.is_kind(&TokenKind::RBrace) {
            Ok(BlockItem::Tail(ts))
        } else {
            self.err(
                "E_PARSE_SEMI",
                "expected ';' or '}' after statement",
                self.cur_span(),
            );
            Err(())
        }
    }

    fn parse_loop_or_par_stmt(&mut self, attrs: Vec<Attr>) -> Result<Stmt, ()> {
        let id = self.alloc_id();
        let start = attrs
            .first()
            .map(|a| a.span)
            .unwrap_or_else(|| self.cur_span());
        if self.eat(&TokenKind::KwPar).is_some() {
            if self.eat(&TokenKind::KwFor).is_some() {
                let var_id = self.alloc_id();
                let (var, var_span) = self.expect_ident()?;
                self.expect(&TokenKind::KwIn, "'in'")?;
                let iter = self.parse_expr()?;
                let body = self.parse_block()?;
                let span = start.merge(body.span);
                Ok(Stmt::ParFor {
                    id,
                    span,
                    attrs,
                    var_id,
                    var,
                    var_span,
                    iter,
                    body,
                })
            } else {
                let body = self.parse_block()?;
                let span = start.merge(body.span);
                Ok(Stmt::ParBlock {
                    id,
                    span,
                    attrs,
                    body,
                })
            }
        } else {
            self.expect(&TokenKind::KwFor, "'for'")?;
            let var_id = self.alloc_id();
            let (var, var_span) = self.expect_ident()?;
            self.expect(&TokenKind::KwIn, "'in'")?;
            let iter = self.parse_expr()?;
            let body = self.parse_block()?;
            let span = start.merge(body.span);
            Ok(Stmt::For {
                id,
                span,
                attrs,
                var_id,
                var,
                var_span,
                iter,
                body,
            })
        }
    }

    fn parse_let_tail(&mut self, attrs: Vec<Attr>) -> Result<TailStmt, ()> {
        let id = self.alloc_id();
        let start = attrs
            .first()
            .map(|a| a.span)
            .unwrap_or_else(|| self.cur_span());
        self.expect(&TokenKind::KwLet, "'let'")?;
        let is_mut = self.eat(&TokenKind::KwMut).is_some();
        let pattern = self.parse_pattern()?;
        let ty = if self.eat(&TokenKind::Colon).is_some() {
            Some(self.parse_type()?)
        } else {
            None
        };
        self.expect(&TokenKind::Eq, "'='")?;
        let init = self.parse_expr()?;
        let span = start.merge(init.span);
        Ok(TailStmt::Let {
            id,
            span,
            attrs,
            is_mut,
            pattern,
            ty,
            init,
        })
    }

    fn parse_tail_stmt(&mut self) -> Result<TailStmt, ()> {
        match self.peek() {
            Some(TokenKind::KwLet) => self.parse_let_tail(Vec::new()),
            Some(TokenKind::KwReturn) => {
                let id = self.alloc_id();
                let start = self.advance().expect("checked").span;
                let value = if self.starts_expr() {
                    Some(self.parse_expr()?)
                } else {
                    None
                };
                let end = value.as_ref().map(|e| e.span).unwrap_or(start);
                Ok(TailStmt::Return {
                    id,
                    span: start.merge(end),
                    value,
                })
            }
            Some(TokenKind::KwBreak) => {
                let id = self.alloc_id();
                let start = self.advance().expect("checked").span;
                let value = if self.starts_expr() {
                    Some(self.parse_expr()?)
                } else {
                    None
                };
                let end = value.as_ref().map(|e| e.span).unwrap_or(start);
                Ok(TailStmt::Break {
                    id,
                    span: start.merge(end),
                    value,
                })
            }
            Some(TokenKind::KwContinue) => {
                let id = self.alloc_id();
                let span = self.advance().expect("checked").span;
                Ok(TailStmt::Continue { id, span })
            }
            Some(TokenKind::KwInvariant) => {
                let id = self.alloc_id();
                let start = self.advance().expect("checked").span;
                let cond = self.parse_expr()?;
                let span = start.merge(cond.span);
                Ok(TailStmt::Invariant { id, span, cond })
            }
            Some(TokenKind::KwAssert) => {
                let id = self.alloc_id();
                let start = self.advance().expect("checked").span;
                let cond = self.parse_expr()?;
                let span = start.merge(cond.span);
                Ok(TailStmt::Assert { id, span, cond })
            }
            _ => {
                let lhs = self.parse_expr()?;
                if let Some(op) = self.peek_assign_op() {
                    if !is_unary_expr(&lhs, &self.paren_wrapped_exprs) {
                        self.err(
                            "E_PARSE_ASSIGN",
                            "invalid assignment left-hand side",
                            lhs.span,
                        );
                        return Err(());
                    }
                    self.advance();
                    let rhs = self.parse_expr()?;
                    let id = self.alloc_id();
                    let span = lhs.span.merge(rhs.span);
                    Ok(TailStmt::Assign { id, span, lhs, op, rhs })
                } else {
                    Ok(TailStmt::Expr(lhs))
                }
            }
        }
    }

    fn peek_assign_op(&self) -> Option<AssignOp> {
        match self.peek() {
            Some(TokenKind::Eq) => Some(AssignOp::Assign),
            Some(TokenKind::PlusEq) => Some(AssignOp::AddAssign),
            Some(TokenKind::MinusEq) => Some(AssignOp::SubAssign),
            Some(TokenKind::StarEq) => Some(AssignOp::MulAssign),
            Some(TokenKind::SlashEq) => Some(AssignOp::DivAssign),
            _ => None,
        }
    }

    fn starts_expr(&self) -> bool {
        matches!(
            self.peek(),
            Some(
                TokenKind::IntLit { .. }
                    | TokenKind::FloatLit { .. }
                    | TokenKind::StrLit(_)
                    | TokenKind::CharLit(_)
                    | TokenKind::KwTrue
                    | TokenKind::KwFalse
                    | TokenKind::Ident(_)
                    | TokenKind::LParen
                    | TokenKind::LBracket
                    | TokenKind::LBrace
                    | TokenKind::KwRegion
                    | TokenKind::KwAlloc
                    | TokenKind::KwQreg
                    | TokenKind::KwTensor
                    | TokenKind::KwMps
                    | TokenKind::KwContract
                    | TokenKind::Bang
                    | TokenKind::Minus
                    | TokenKind::Star
                    | TokenKind::Amp
                    | TokenKind::KwIf
                    | TokenKind::KwMatch
                    | TokenKind::KwPar
                    | TokenKind::OrOr
                    | TokenKind::Pipe
            )
        )
    }

    fn parse_pattern(&mut self) -> Result<Pattern, ()> {
        let id = self.alloc_id();
        let start = self.cur_span();
        match self.peek().cloned() {
            Some(TokenKind::Underscore) => {
                let span = self.advance().expect("checked").span;
                Ok(Pattern {
                    id,
                    span,
                    kind: PatternKind::Wildcard,
                })
            }
            Some(TokenKind::IntLit { value, suffix, raw }) => {
                let span = self.advance().expect("checked").span;
                Ok(Pattern {
                    id,
                    span,
                    kind: PatternKind::Int { value, suffix, raw },
                })
            }
            Some(TokenKind::CharLit(c)) => {
                let span = self.advance().expect("checked").span;
                Ok(Pattern {
                    id,
                    span,
                    kind: PatternKind::Char(c),
                })
            }
            Some(TokenKind::KwTrue) => {
                let span = self.advance().expect("checked").span;
                Ok(Pattern {
                    id,
                    span,
                    kind: PatternKind::Bool(true),
                })
            }
            Some(TokenKind::KwFalse) => {
                let span = self.advance().expect("checked").span;
                Ok(Pattern {
                    id,
                    span,
                    kind: PatternKind::Bool(false),
                })
            }
            Some(TokenKind::LParen) => {
                self.advance();
                let pats = self.parse_pattern_list()?;
                let end = self.expect(&TokenKind::RParen, "')'")?;
                Ok(Pattern {
                    id,
                    span: start.merge(end),
                    kind: PatternKind::Tuple(pats),
                })
            }
            Some(TokenKind::Ident(_)) => {
                let path = self.parse_path()?;
                if self.eat(&TokenKind::LParen).is_some() {
                    let pats = self.parse_pattern_list()?;
                    let end = self.expect(&TokenKind::RParen, "')'")?;
                    Ok(Pattern {
                        id,
                        span: start.merge(end),
                        kind: PatternKind::VariantTuple {
                            path,
                            patterns: pats,
                        },
                    })
                } else {
                    let span = path.span;
                    Ok(Pattern {
                        id,
                        span,
                        kind: PatternKind::Path(path),
                    })
                }
            }
            other => {
                let found = other
                    .map(|k| format!("{k:?}"))
                    .unwrap_or_else(|| "EOF".to_string());
                self.err(
                    "E_PARSE_PATTERN",
                    format!("expected pattern, found {found}"),
                    self.cur_span(),
                );
                Err(())
            }
        }
    }

    fn parse_pattern_list(&mut self) -> Result<Vec<Pattern>, ()> {
        let mut pats = vec![self.parse_pattern()?];
        while self.eat(&TokenKind::Comma).is_some() {
            pats.push(self.parse_pattern()?);
        }
        Ok(pats)
    }

    fn parse_expr(&mut self) -> Result<Expr, ()> {
        match self.peek() {
            Some(TokenKind::KwIf) => self.parse_if_expr(),
            Some(TokenKind::KwMatch) => self.parse_match_expr(),
            Some(TokenKind::KwPar) if self.peek_at(1) == Some(&TokenKind::KwReduce) => {
                self.parse_par_reduce_expr()
            }
            Some(TokenKind::OrOr | TokenKind::Pipe) => self.parse_closure_expr(),
            _ => self.parse_bin_expr(),
        }
    }

    fn parse_if_expr(&mut self) -> Result<Expr, ()> {
        let mut chain: Vec<(NodeId, Span, Expr, Block)> = Vec::new();
        let mut final_else: Option<ElseBranch> = None;
        loop {
            let id = self.alloc_id();
            let start = self.expect(&TokenKind::KwIf, "'if'")?;
            let cond = self.parse_expr()?;
            let then_block = self.parse_block()?;
            chain.push((id, start, cond, then_block));
            if self.eat(&TokenKind::KwElse).is_some() {
                if self.is_kind(&TokenKind::KwIf) {
                    continue;
                } else {
                    let blk = self.parse_block()?;
                    final_else = Some(ElseBranch::Block(blk));
                    break;
                }
            } else {
                break;
            }
        }
        let mut acc: Option<Expr> = None;
        while let Some((id, start, cond, then_block)) = chain.pop() {
            let else_branch = if let Some(nested) = acc {
                Some(ElseBranch::If(Box::new(nested)))
            } else {
                final_else.take()
            };
            let end = match &else_branch {
                Some(ElseBranch::If(e)) => e.span,
                Some(ElseBranch::Block(b)) => b.span,
                None => then_block.span,
            };
            acc = Some(Expr {
                id,
                span: start.merge(end),
                kind: ExprKind::If {
                    cond: Box::new(cond),
                    then_block,
                    else_branch,
                },
            });
        }
        Ok(acc.expect("if chain non-empty"))
    }

    fn parse_match_expr(&mut self) -> Result<Expr, ()> {
        let id = self.alloc_id();
        let start = self.expect(&TokenKind::KwMatch, "'match'")?;
        let scrutinee = self.parse_expr()?;
        self.expect(&TokenKind::LBrace, "'{'")?;
        let mut arms = Vec::new();
        while !self.is_kind(&TokenKind::RBrace) && !self.at_eof() {
            let arm_id = self.alloc_id();
            let pattern = self.parse_pattern()?;
            self.expect(&TokenKind::FatArrow, "'=>'")?;
            let body = self.parse_expr()?;
            let span = pattern.span.merge(body.span);
            arms.push(MatchArm {
                id: arm_id,
                span,
                pattern,
                body,
            });
            if !self.eat_sep() {
                break;
            }
        }
        let end = self.expect(&TokenKind::RBrace, "'}'")?;
        Ok(Expr {
            id,
            span: start.merge(end),
            kind: ExprKind::Match {
                scrutinee: Box::new(scrutinee),
                arms,
            },
        })
    }

    fn parse_par_reduce_expr(&mut self) -> Result<Expr, ()> {
        let id = self.alloc_id();
        let start = self.expect(&TokenKind::KwPar, "'par'")?;
        self.expect(&TokenKind::KwReduce, "'reduce'")?;
        self.expect(&TokenKind::LParen, "'('")?;
        let op = match self.peek().cloned() {
            Some(TokenKind::Plus) => {
                self.advance();
                ReduceOp::Add
            }
            Some(TokenKind::Star) => {
                self.advance();
                ReduceOp::Mul
            }
            Some(TokenKind::Amp) => {
                self.advance();
                ReduceOp::BitAnd
            }
            Some(TokenKind::Pipe) => {
                self.advance();
                ReduceOp::BitOr
            }
            Some(TokenKind::Caret) => {
                self.advance();
                ReduceOp::BitXor
            }
            Some(TokenKind::Ident(s)) => {
                self.advance();
                ReduceOp::Ident(s)
            }
            _ => {
                self.err("E_PARSE_REDUCE", "expected reduce operator", self.cur_span());
                return Err(());
            }
        };
        self.expect(&TokenKind::Comma, "','")?;
        let init = self.parse_expr()?;
        self.expect(&TokenKind::RParen, "')'")?;
        self.expect(&TokenKind::KwFor, "'for'")?;
        let var_id = self.alloc_id();
        let (var, var_span) = self.expect_ident()?;
        self.expect(&TokenKind::KwIn, "'in'")?;
        let iter = self.parse_expr()?;
        let body = self.parse_block()?;
        let span = start.merge(body.span);
        Ok(Expr {
            id,
            span,
            kind: ExprKind::ParReduce {
                op,
                init: Box::new(init),
                var_id,
                var,
                var_span,
                iter: Box::new(iter),
                body,
            },
        })
    }

    fn parse_closure_expr(&mut self) -> Result<Expr, ()> {
        let id = self.alloc_id();
        let start = self.cur_span();
        if self.eat(&TokenKind::OrOr).is_some() {
            let body = self.parse_expr()?;
            let span = start.merge(body.span);
            return Ok(Expr {
                id,
                span,
                kind: ExprKind::Closure {
                    zero_arg_or_or: true,
                    params: Vec::new(),
                    body: Box::new(body),
                },
            });
        }
        self.expect(&TokenKind::Pipe, "'|'")?;
        let mut params = Vec::new();
        let (first, first_span) = self.expect_ident()?;
        params.push(ClosureParam {
            id: self.alloc_id(),
            name: first,
            span: first_span,
        });
        while self.eat(&TokenKind::Comma).is_some() {
            let (name, p_span) = self.expect_ident()?;
            params.push(ClosureParam {
                id: self.alloc_id(),
                name,
                span: p_span,
            });
        }
        self.expect(&TokenKind::Pipe, "'|'")?;
        let body = self.parse_expr()?;
        let span = start.merge(body.span);
        Ok(Expr {
            id,
            span,
            kind: ExprKind::Closure {
                zero_arg_or_or: false,
                params,
                body: Box::new(body),
            },
        })
    }

    fn parse_bin_expr(&mut self) -> Result<Expr, ()> {
        self.parse_range_expr()
    }

    fn parse_range_expr(&mut self) -> Result<Expr, ()> {
        let lhs = self.parse_or_expr()?;
        let inclusive = match self.peek() {
            Some(TokenKind::DotDot) => false,
            Some(TokenKind::DotDotEq) => true,
            _ => return Ok(lhs),
        };
        self.advance();
        let rhs = self.parse_or_expr()?;
        let id = self.alloc_id();
        let span = lhs.span.merge(rhs.span);
        Ok(Expr {
            id,
            span,
            kind: ExprKind::Range {
                inclusive,
                start: Box::new(lhs),
                end: Box::new(rhs),
            },
        })
    }

    fn parse_or_expr(&mut self) -> Result<Expr, ()> {
        let mut lhs = self.parse_and_expr()?;
        while self.eat(&TokenKind::OrOr).is_some() {
            let rhs = self.parse_and_expr()?;
            let id = self.alloc_id();
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                id,
                span,
                kind: ExprKind::Binary {
                    op: BinOp::OrOr,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
            };
        }
        Ok(lhs)
    }

    fn parse_and_expr(&mut self) -> Result<Expr, ()> {
        let mut lhs = self.parse_cmp_expr()?;
        while self.eat(&TokenKind::AndAnd).is_some() {
            let rhs = self.parse_cmp_expr()?;
            let id = self.alloc_id();
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                id,
                span,
                kind: ExprKind::Binary {
                    op: BinOp::AndAnd,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
            };
        }
        Ok(lhs)
    }

    fn parse_cmp_expr(&mut self) -> Result<Expr, ()> {
        let lhs = self.parse_bitor_expr()?;
        let op = match self.peek() {
            Some(TokenKind::EqEq) => BinOp::Eq,
            Some(TokenKind::Neq) => BinOp::Neq,
            Some(TokenKind::Lt) => BinOp::Lt,
            Some(TokenKind::Le) => BinOp::Le,
            Some(TokenKind::Gt) => BinOp::Gt,
            Some(TokenKind::Ge) => BinOp::Ge,
            _ => return Ok(lhs),
        };
        self.advance();
        let rhs = self.parse_bitor_expr()?;
        let id = self.alloc_id();
        let span = lhs.span.merge(rhs.span);
        Ok(Expr {
            id,
            span,
            kind: ExprKind::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            },
        })
    }

    fn parse_bitor_expr(&mut self) -> Result<Expr, ()> {
        let mut lhs = self.parse_bitxor_expr()?;
        while self.eat(&TokenKind::Pipe).is_some() {
            let rhs = self.parse_bitxor_expr()?;
            let id = self.alloc_id();
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                id,
                span,
                kind: ExprKind::Binary {
                    op: BinOp::BitOr,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
            };
        }
        Ok(lhs)
    }

    fn parse_bitxor_expr(&mut self) -> Result<Expr, ()> {
        let mut lhs = self.parse_bitand_expr()?;
        while self.eat(&TokenKind::Caret).is_some() {
            let rhs = self.parse_bitand_expr()?;
            let id = self.alloc_id();
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                id,
                span,
                kind: ExprKind::Binary {
                    op: BinOp::BitXor,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
            };
        }
        Ok(lhs)
    }

    fn parse_bitand_expr(&mut self) -> Result<Expr, ()> {
        let mut lhs = self.parse_shift_expr()?;
        while self.eat(&TokenKind::Amp).is_some() {
            let rhs = self.parse_shift_expr()?;
            let id = self.alloc_id();
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                id,
                span,
                kind: ExprKind::Binary {
                    op: BinOp::BitAnd,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
            };
        }
        Ok(lhs)
    }

    fn parse_shift_expr(&mut self) -> Result<Expr, ()> {
        let mut lhs = self.parse_add_expr()?;
        loop {
            let op = match self.peek() {
                Some(TokenKind::LShift) => BinOp::Shl,
                Some(TokenKind::RShift) => BinOp::Shr,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_add_expr()?;
            let id = self.alloc_id();
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                id,
                span,
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
            };
        }
        Ok(lhs)
    }

    fn parse_add_expr(&mut self) -> Result<Expr, ()> {
        let mut lhs = self.parse_mul_expr()?;
        loop {
            let op = match self.peek() {
                Some(TokenKind::Plus) => BinOp::Add,
                Some(TokenKind::Minus) => BinOp::Sub,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_mul_expr()?;
            let id = self.alloc_id();
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                id,
                span,
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
            };
        }
        Ok(lhs)
    }

    fn parse_mul_expr(&mut self) -> Result<Expr, ()> {
        let mut lhs = self.parse_cast_expr()?;
        loop {
            let op = match self.peek() {
                Some(TokenKind::Star) => BinOp::Mul,
                Some(TokenKind::Slash) => BinOp::Div,
                Some(TokenKind::Percent) => BinOp::Rem,
                Some(TokenKind::At) => BinOp::MatMul,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_cast_expr()?;
            let id = self.alloc_id();
            let span = lhs.span.merge(rhs.span);
            lhs = Expr {
                id,
                span,
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
            };
        }
        Ok(lhs)
    }

    fn parse_cast_expr(&mut self) -> Result<Expr, ()> {
        let mut expr = self.parse_unary_expr()?;
        while self.eat(&TokenKind::KwAs).is_some() {
            let ty = self.parse_cast_type()?;
            let id = self.alloc_id();
            let end = self.prev_span();
            let span = expr.span.merge(end);
            expr = Expr {
                id,
                span,
                kind: ExprKind::Cast {
                    expr: Box::new(expr),
                    ty,
                },
            };
        }
        Ok(expr)
    }

    fn parse_unary_expr(&mut self) -> Result<Expr, ()> {
        let start = self.cur_span();
        let op = match self.peek() {
            Some(TokenKind::Bang) => {
                self.advance();
                UnaryOp::Not
            }
            Some(TokenKind::Minus) => {
                self.advance();
                UnaryOp::Neg
            }
            Some(TokenKind::Star) => {
                self.advance();
                UnaryOp::Deref
            }
            Some(TokenKind::Amp) => {
                self.advance();
                if self.eat(&TokenKind::KwMut).is_some() {
                    UnaryOp::RefMut
                } else {
                    UnaryOp::Ref
                }
            }
            _ => return self.parse_postfix_expr(),
        };
        let inner = self.parse_unary_expr()?;
        let id = self.alloc_id();
        let span = start.merge(inner.span);
        Ok(Expr {
            id,
            span,
            kind: ExprKind::Unary {
                op,
                expr: Box::new(inner),
            },
        })
    }

    fn parse_postfix_expr(&mut self) -> Result<Expr, ()> {
        let mut expr = self.parse_primary_expr()?;
        loop {
            if self.eat(&TokenKind::Dot).is_some() {
                let (field, f_span) = self.expect_ident()?;
                let id = self.alloc_id();
                let span = expr.span.merge(f_span);
                expr = Expr {
                    id,
                    span,
                    kind: ExprKind::FieldAccess {
                        target: Box::new(expr),
                        field,
                    },
                };
            } else if self.eat(&TokenKind::LParen).is_some() {
                let args = self.parse_opt_arg_list()?;
                let mut end = self.expect(&TokenKind::RParen, "')'")?;
                let in_region = if self.eat(&TokenKind::KwIn).is_some() {
                    let (rname, rspan) = self.expect_ident()?;
                    end = rspan;
                    Some(rname)
                } else {
                    None
                };
                let id = self.alloc_id();
                let span = expr.span.merge(end);
                expr = Expr {
                    id,
                    span,
                    kind: ExprKind::Call {
                        callee: Box::new(expr),
                        args,
                        in_region,
                    },
                };
            } else if self.eat(&TokenKind::LBracket).is_some() {
                let indices = self.parse_expr_list()?;
                let end = self.expect(&TokenKind::RBracket, "']'")?;
                let id = self.alloc_id();
                let span = expr.span.merge(end);
                expr = Expr {
                    id,
                    span,
                    kind: ExprKind::Index {
                        target: Box::new(expr),
                        indices,
                    },
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_primary_expr(&mut self) -> Result<Expr, ()> {
        let id = self.alloc_id();
        let start = self.cur_span();
        match self.peek().cloned() {
            Some(TokenKind::IntLit { value, suffix, raw }) => {
                let span = self.advance().expect("checked").span;
                Ok(Expr {
                    id,
                    span,
                    kind: ExprKind::Literal(Literal::Int { value, suffix, raw }),
                })
            }
            Some(TokenKind::FloatLit { value, suffix, raw }) => {
                let span = self.advance().expect("checked").span;
                Ok(Expr {
                    id,
                    span,
                    kind: ExprKind::Literal(Literal::Float { value, suffix, raw }),
                })
            }
            Some(TokenKind::StrLit(s)) => {
                let span = self.advance().expect("checked").span;
                Ok(Expr {
                    id,
                    span,
                    kind: ExprKind::Literal(Literal::Str(s)),
                })
            }
            Some(TokenKind::CharLit(c)) => {
                let span = self.advance().expect("checked").span;
                Ok(Expr {
                    id,
                    span,
                    kind: ExprKind::Literal(Literal::Char(c)),
                })
            }
            Some(TokenKind::KwTrue) => {
                let span = self.advance().expect("checked").span;
                Ok(Expr {
                    id,
                    span,
                    kind: ExprKind::Literal(Literal::Bool(true)),
                })
            }
            Some(TokenKind::KwFalse) => {
                let span = self.advance().expect("checked").span;
                Ok(Expr {
                    id,
                    span,
                    kind: ExprKind::Literal(Literal::Bool(false)),
                })
            }
            Some(TokenKind::Ident(_)) => {
                let path = self.parse_path()?;
                let span = path.span;
                Ok(Expr {
                    id,
                    span,
                    kind: ExprKind::Path(path),
                })
            }
            Some(TokenKind::LParen) => {
                self.advance();
                if let Some(end) = self.eat(&TokenKind::RParen) {
                    return Ok(Expr {
                        id,
                        span: start.merge(end),
                        kind: ExprKind::Unit,
                    });
                }
                let first = self.parse_expr()?;
                if self.eat(&TokenKind::Comma).is_some() {
                    let mut elems = vec![first];
                    elems.extend(self.parse_expr_list()?);
                    let end = self.expect(&TokenKind::RParen, "')'")?;
                    Ok(Expr {
                        id,
                        span: start.merge(end),
                        kind: ExprKind::Tuple(elems),
                    })
                } else {
                    self.expect(&TokenKind::RParen, "')'")?;
                    self.paren_wrapped_exprs.insert(first.id);
                    Ok(first)
                }
            }
            Some(TokenKind::LBracket) => {
                self.advance();
                let elems = self.parse_opt_expr_list()?;
                let end = self.expect(&TokenKind::RBracket, "']'")?;
                Ok(Expr {
                    id,
                    span: start.merge(end),
                    kind: ExprKind::Array(elems),
                })
            }
            Some(TokenKind::LBrace) => {
                let blk = self.parse_block()?;
                let span = blk.span;
                Ok(Expr {
                    id: blk.id,
                    span,
                    kind: ExprKind::Block(blk),
                })
            }
            Some(TokenKind::KwRegion) => {
                self.advance();
                let (name, name_span) = self.expect_ident()?;
                let body = self.parse_block()?;
                let span = start.merge(body.span);
                Ok(Expr {
                    id,
                    span,
                    kind: ExprKind::Region {
                        name,
                        name_span,
                        body,
                    },
                })
            }
            Some(TokenKind::KwAlloc) => {
                self.advance();
                self.expect(&TokenKind::Lt, "'<'")?;
                let ty = self.parse_type()?;
                self.expect_gt()?;
                self.expect(&TokenKind::LParen, "'('")?;
                let size = self.parse_expr()?;
                let mut end = self.expect(&TokenKind::RParen, "')'")?;
                let in_region = if self.eat(&TokenKind::KwIn).is_some() {
                    let (r, rs) = self.expect_ident()?;
                    end = rs;
                    Some(r)
                } else {
                    None
                };
                Ok(Expr {
                    id,
                    span: start.merge(end),
                    kind: ExprKind::Alloc {
                        ty,
                        size: Box::new(size),
                        in_region,
                    },
                })
            }
            Some(TokenKind::KwQreg) => {
                self.advance();
                self.expect(&TokenKind::Lt, "'<'")?;
                let dim = self.parse_const_dim()?;
                self.expect_gt()?;
                self.expect(&TokenKind::LParen, "'('")?;
                let end = self.expect(&TokenKind::RParen, "')'")?;
                Ok(Expr {
                    id,
                    span: start.merge(end),
                    kind: ExprKind::QRegNew { dim },
                })
            }
            Some(TokenKind::KwTensor) => {
                self.advance();
                self.expect(&TokenKind::Lt, "'<'")?;
                let elem_ty = self.parse_type()?;
                self.expect_gt()?;
                self.expect(&TokenKind::LBracket, "'['")?;
                let dims = self.parse_expr_list()?;
                self.expect(&TokenKind::RBracket, "']'")?;
                self.expect(&TokenKind::LParen, "'('")?;
                let args = self.parse_opt_arg_list()?;
                let end = self.expect(&TokenKind::RParen, "')'")?;
                Ok(Expr {
                    id,
                    span: start.merge(end),
                    kind: ExprKind::TensorNew {
                        elem_ty,
                        dims,
                        args,
                    },
                })
            }
            Some(TokenKind::KwMps) => {
                self.advance();
                self.expect(&TokenKind::Lt, "'<'")?;
                let elem_ty = self.parse_type()?;
                self.expect_gt()?;
                self.expect(&TokenKind::LBracket, "'['")?;
                let length = self.parse_expr()?;
                self.expect(&TokenKind::Semi, "';'")?;
                let chi = self.parse_expr()?;
                self.expect(&TokenKind::RBracket, "']'")?;
                self.expect(&TokenKind::LParen, "'('")?;
                let args = self.parse_opt_arg_list()?;
                let end = self.expect(&TokenKind::RParen, "')'")?;
                Ok(Expr {
                    id,
                    span: start.merge(end),
                    kind: ExprKind::MpsNew {
                        elem_ty,
                        length: Box::new(length),
                        chi: Box::new(chi),
                        args,
                    },
                })
            }
            Some(TokenKind::KwContract) => {
                self.advance();
                self.expect(&TokenKind::LParen, "'('")?;
                let mut terms = vec![self.parse_contract_term()?];
                while self.eat(&TokenKind::Star).is_some() {
                    terms.push(self.parse_contract_term()?);
                }
                self.expect(&TokenKind::Arrow, "'->'")?;
                self.expect(&TokenKind::LBracket, "'['")?;
                let out_indices = if self.is_kind(&TokenKind::RBracket) {
                    Vec::new()
                } else {
                    self.parse_ident_list()?
                };
                self.expect(&TokenKind::RBracket, "']'")?;
                let end = self.expect(&TokenKind::RParen, "')'")?;
                Ok(Expr {
                    id,
                    span: start.merge(end),
                    kind: ExprKind::TensorContract { terms, out_indices },
                })
            }
            other => {
                let found = other
                    .map(|k| format!("{k:?}"))
                    .unwrap_or_else(|| "EOF".to_string());
                self.err(
                    "E_PARSE_EXPR",
                    format!("expected expression, found {found}"),
                    self.cur_span(),
                );
                Err(())
            }
        }
    }

    fn parse_contract_term(&mut self) -> Result<ContractTerm, ()> {
        let id = self.alloc_id();
        let (tensor, start) = self.expect_ident()?;
        self.expect(&TokenKind::LBracket, "'['")?;
        let indices = self.parse_ident_list()?;
        let end = self.expect(&TokenKind::RBracket, "']'")?;
        Ok(ContractTerm {
            id,
            span: start.merge(end),
            tensor,
            indices,
        })
    }

    fn parse_opt_arg_list(&mut self) -> Result<Vec<Arg>, ()> {
        if self.is_kind(&TokenKind::RParen) {
            return Ok(Vec::new());
        }
        self.parse_arg_list()
    }

    fn parse_arg_list(&mut self) -> Result<Vec<Arg>, ()> {
        let mut args = vec![self.parse_arg()?];
        while self.eat(&TokenKind::Comma).is_some() {
            if self.is_kind(&TokenKind::RParen) {
                break;
            }
            args.push(self.parse_arg()?);
        }
        Ok(args)
    }

    fn parse_arg(&mut self) -> Result<Arg, ()> {
        let id = self.alloc_id();
        let start = self.cur_span();
        if matches!(self.peek(), Some(TokenKind::Ident(_)))
            && self.peek_at(1) == Some(&TokenKind::Colon)
        {
            let (name, _) = self.expect_ident()?;
            self.advance(); // ':'
            let value = self.parse_expr()?;
            let span = start.merge(value.span);
            Ok(Arg {
                id,
                span,
                name: Some(name),
                value,
            })
        } else {
            let value = self.parse_expr()?;
            let span = value.span;
            Ok(Arg {
                id,
                span,
                name: None,
                value,
            })
        }
    }

    fn parse_opt_expr_list(&mut self) -> Result<Vec<Expr>, ()> {
        let mut list = Vec::new();
        while !self.is_kind(&TokenKind::RBracket) && !self.at_eof() {
            list.push(self.parse_expr()?);
            if self.eat(&TokenKind::Comma).is_none() {
                break;
            }
        }
        Ok(list)
    }

    fn parse_expr_list(&mut self) -> Result<Vec<Expr>, ()> {
        let mut list = vec![self.parse_expr()?];
        while self.eat(&TokenKind::Comma).is_some() {
            list.push(self.parse_expr()?);
        }
        Ok(list)
    }
}

enum BlockItem {
    Stmt(Stmt),
    Tail(TailStmt),
}

fn is_unary_expr(expr: &Expr, paren_wrapped: &HashSet<NodeId>) -> bool {
    paren_wrapped.contains(&expr.id)
        || !matches!(
            expr.kind,
            ExprKind::Binary { .. }
                | ExprKind::Range { .. }
                | ExprKind::Cast { .. }
                | ExprKind::If { .. }
                | ExprKind::Match { .. }
                | ExprKind::ParReduce { .. }
                | ExprKind::Closure { .. }
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use phase_lexer::tokenize;

    fn parse(src: &str) -> Result<Program, Vec<ParseDiag>> {
        let toks = tokenize(0, src).expect("lex");
        parse_program(&toks)
    }

    #[test]
    fn test_parse_all_five_examples() {
        let files = [
            include_str!("../../../examples/side_by_side/01_parallel_reduce/phase.ph"),
            include_str!("../../../examples/side_by_side/02_matmul_tile/phase.ph"),
            include_str!("../../../examples/side_by_side/03_graph_pagerank/phase.ph"),
            include_str!("../../../examples/side_by_side/04_mps_autodiff/phase.ph"),
            include_str!("../../../examples/side_by_side/05_vqe_hybrid/phase.ph"),
        ];
        for (i, src) in files.iter().enumerate() {
            let prog = parse(src).unwrap_or_else(|e| panic!("example {} failed: {:?}", i + 1, e));
            assert!(!prog.items.is_empty());
        }
    }

    #[test]
    fn test_rshift_generic_splitting_and_edge_cases() {
        let src = r#"
type Q = qreg<4>
type B = qbit
type Nested = Vec<qreg<2>>
type Deep = Vec<Vec<Vec<i32>>>
fn pick<@r, T: Dup>(a: &tensor<Complex<f64>>[4, 4]@r, b: &T@r) -> &T@r {
    let f = || a
    let c = 'a'
    let x = -1 as i64
    let y = (a as Foo).bar
    let z = region r2 {
        let k = alloc<f64>(8 >> 1) in r2
        k
    }
    return b
}
"#;
        let prog = parse(src).expect("edge cases parse");
        assert_eq!(prog.items.len(), 5);
    }

    #[test]
    fn test_fn_region_and_extern() {
        let src = r#"
extern "C" fn puts(s: *u8) -> i32;
extern "C" {
    fn malloc(n: usize) -> *mut u8;
    fn free(p: *mut u8);
}
fn apply(f: fn@r(&f64@r) -> f64, x: &f64@r) in r -> f64 {
    f(x)
}
"#;
        let prog = parse(src).expect("extern & fn@r parse");
        assert_eq!(prog.items.len(), 3);
    }

    #[test]
    fn test_parse_error_recovery() {
        let bad = parse("fn ok() {}\nfn broken( { }\nfn also_ok() {}\n");
        assert!(bad.is_err());

        let bad_attr = parse("#empty()\nfn f() {}\n");
        assert!(bad_attr.is_err());

        let bad_assign = parse("fn f(a: i32, b: i32) { a + b = 1 }\n");
        assert!(bad_assign.is_err());

        let ok_paren_assign = parse("fn f(mut x: i32) { (x) = 1 }\n");
        assert!(ok_paren_assign.is_ok());
    }
}
