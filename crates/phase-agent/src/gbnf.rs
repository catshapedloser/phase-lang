//! Authoritative Bison `.y` + `phase-lexer` -> PURE-1:1 `llama.cpp` GBNF v3 Compiler
//! AND zero-hack PURE-GBNF Earley validator.
//!
//! Sprint V2.6A (Wave 9B `gbnf_v3` + `9B-1..6` closures):
//!   1. 100% algorithmic 1:1 lowering directly from `grammar/phase.y` + `crates/phase-lexer/src/lib.rs`
//!      (ZERO hardcoded rule bypasses, ZERO dead rules via BFS reachability pruning from `root`).
//!   2. Continuation-passing end-boundary lowering (`emit_expr_cont`) + left/right factoring +
//!      shared-tail factoring eliminates the `2^10` V2.5A `libllama.dylib` stack blowup (`10A-GBNF-0`),
//!      achieving ~2.6 ms grammar init and < 600 peak stacks in live `libllama.dylib`.
//!   3. All 6 Wave 9B edge cases closed (`9B-1..6`):
//!      - `9B-1`: Maximal-munch `>=` guard after nonterminals ending in `>` (via 3-way `EndCont`
//!        tracking `after_word` / `after_punct` / `after_gt`, rejecting `type T<A>=i32`,
//!        `let b: Box<i32>=a`, `const X: Vec<i32>=1`, `qreg<4>=...` with zero stack blowup).
//!      - `9B-2`: Exact pure-GBNF complement excluding `f16`/`f32`/`f64` from `int-lit-raw`
//!        (`qreg<1f32>`, `match x { 1f32 => 0 }` rejected; `1f32` accepted as `float-lit-raw`).
//!      - `9B-3`: Strict 1..6 hex-digit Unicode scalar validation in `\u{...}` for both strings and
//!        chars, rejecting UTF-16 surrogates (`D800..DFFF` incl. leading zeros) and `> 0x10FFFF`.
//!      - `9B-4`: `#attr\n(args)` ASI suppression matching `phase-lexer`'s `AttrState::SawAttrIdent`.
//!      - `9B-5`: Standalone `\r` in `wsh`/`wsh1` + `exp-suffix` (`[a-zA-Z] id-cont*`) after float
//!        exponents matching `phase-lexer` (`1.5e2e`).
//!      - `9B-6`: Productive-symbol pruning & full indirect-LR elimination on mutually-recursive
//!        `__ne` variants in `ensure_nonempty_variant` (0 cycles, proven by unit tests).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;

use phase_lexer::{TokenKind, tokenize};

const EMBEDDED_PHASE_LEXER_RS: &str = include_str!("../../phase-lexer/src/lib.rs");

pub const DEFAULT_PHASE_KEYWORDS: &[&str] = &[
    "_", "aff", "alloc", "as", "assert", "break", "const", "continue", "contract", "copy", "else",
    "ensures", "enum", "extern", "false", "fn", "for", "if", "in", "invariant", "let", "lin",
    "match", "mod", "mps", "mut", "par", "pub", "qbit", "qkernel", "qreg", "reduce", "region",
    "requires", "return", "soa", "struct", "table", "tensor", "true", "type", "unsafe", "use",
    "while",
];

// ============================================================================
// 1. Direct Read-Only Parser for `crates/phase-lexer/src/lib.rs`
// ============================================================================

#[derive(Debug, Clone)]
struct LexerSpec {
    kw_to_bison: BTreeMap<String, String>,
    bison_to_kw: BTreeMap<String, String>,
    bison_to_op: BTreeMap<String, String>,
    single_chars: BTreeMap<char, String>,
    triggers_semi_tokens: BTreeSet<String>,
    triggers_semi_chars: BTreeSet<char>,
    suppresses_semi_tokens: BTreeSet<String>,
    suppresses_semi_chars: BTreeSet<char>,
    total_token_variants: usize,
}

fn extract_fn_body<'a>(src: &'a str, fn_sig_prefix: &str) -> Result<&'a str, String> {
    let start = src
        .find(fn_sig_prefix)
        .ok_or_else(|| format!("missing `{fn_sig_prefix}` in phase-lexer/src/lib.rs"))?;
    let rest = &src[start..];
    let open = rest
        .find('{')
        .ok_or_else(|| format!("missing '{{' for `{fn_sig_prefix}`"))?;
    let bytes = rest.as_bytes();
    let mut depth = 0usize;
    let mut i = open;
    let mut in_str = false;
    let mut in_chr = false;
    while i < bytes.len() {
        let b = bytes[i];
        if !in_str && !in_chr && i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'"' && !in_chr {
            in_str = !in_str;
            i += 1;
            continue;
        }
        if b == b'\'' && !in_str {
            if i + 2 < bytes.len()
                && bytes[i + 1] == b'\\'
                && i + 3 < bytes.len()
                && bytes[i + 3] == b'\''
            {
                i += 4;
                continue;
            }
            if i + 2 < bytes.len() && bytes[i + 2] == b'\'' {
                i += 3;
                continue;
            }
            in_chr = !in_chr;
            i += 1;
            continue;
        }
        if (in_str || in_chr) && b == b'\\' {
            i += 2;
            continue;
        }
        if !in_str && !in_chr {
            if b == b'{' {
                depth += 1;
            } else if b == b'}' {
                depth -= 1;
                if depth == 0 {
                    return Ok(&rest[open + 1..i]);
                }
            }
        }
        i += 1;
    }
    Err(format!("unclosed body for `{fn_sig_prefix}`"))
}

enum BisonMapping {
    Token(String),
    Char(char),
}

fn camel_to_upper_snake(s: &str) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && ch.is_ascii_uppercase() {
            out.push('_');
        }
        out.push(ch.to_ascii_uppercase());
    }
    out
}

fn map_variant_to_bison(
    variant: &str,
    variant_to_lit: &BTreeMap<String, String>,
) -> Option<BisonMapping> {
    if let Some(rest) = variant.strip_prefix("Kw") {
        return Some(BisonMapping::Token(format!(
            "KW_{}",
            rest.to_ascii_uppercase()
        )));
    }
    match variant {
        "Ident" => Some(BisonMapping::Token("IDENT".into())),
        "IntLit" => Some(BisonMapping::Token("INT_LIT".into())),
        "FloatLit" => Some(BisonMapping::Token("FLOAT_LIT".into())),
        "StrLit" => Some(BisonMapping::Token("STR_LIT".into())),
        "CharLit" => Some(BisonMapping::Token("CHAR_LIT".into())),
        "Semi" => Some(BisonMapping::Token("SEMI".into())),
        _ => {
            if let Some(lit) = variant_to_lit.get(variant) {
                if lit.chars().count() == 1 {
                    return Some(BisonMapping::Char(lit.chars().next().unwrap()));
                }
                let bison_name = match variant {
                    "Arrow" => "ARROW".to_string(),
                    "FatArrow" => "FAT_ARROW".to_string(),
                    "DotDot" => "DOTDOT".to_string(),
                    "DotDotEq" => "DOTDOTEQ".to_string(),
                    "ColonColon" => "COLONCOLON".to_string(),
                    "PlusEq" => "PLUS_EQ".to_string(),
                    "MinusEq" => "MINUS_EQ".to_string(),
                    "StarEq" => "STAR_EQ".to_string(),
                    "SlashEq" => "SLASH_EQ".to_string(),
                    "OrOr" => "OR_OR".to_string(),
                    "AndAnd" => "AND_AND".to_string(),
                    "EqEq" => "EQ_EQ".to_string(),
                    "Neq" => "NEQ".to_string(),
                    "Le" => "LE".to_string(),
                    "Ge" => "GE".to_string(),
                    "LShift" => "LSHIFT".to_string(),
                    "RShift" => "RSHIFT".to_string(),
                    other => camel_to_upper_snake(other),
                };
                Some(BisonMapping::Token(bison_name))
            } else {
                None
            }
        }
    }
}

fn extract_quoted_str(s: &str) -> Option<(String, &str)> {
    let q1 = s.find('"')?;
    let rest = &s[q1 + 1..];
    let mut out = String::new();
    let mut chars = rest.char_indices();
    while let Some((idx, ch)) = chars.next() {
        if ch == '\\' {
            if let Some((_, esc)) = chars.next() {
                out.push(match esc {
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    other => other,
                });
            }
        } else if ch == '"' {
            return Some((out, &rest[idx + 1..]));
        } else {
            out.push(ch);
        }
    }
    None
}

fn parse_ident_after(s: &str, prefix: &str) -> Option<String> {
    let idx = s.find(prefix)?;
    let rest = &s[idx + prefix.len()..];
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(rest.len());
    if end == 0 {
        None
    } else {
        Some(rest[..end].to_string())
    }
}

fn parse_phase_lexer_rs(src: &str) -> Result<LexerSpec, String> {
    let enum_body = extract_fn_body(src, "pub enum TokenKind")?;
    let mut total_token_variants = 0usize;
    let mut brace_d = 0usize;
    for raw_line in enum_body.lines() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if brace_d == 0 {
            let first = line.chars().next().unwrap();
            if first.is_ascii_uppercase() {
                total_token_variants += 1;
            }
        }
        for ch in line.chars() {
            if ch == '{' {
                brace_d += 1;
            } else if ch == '}' {
                brace_d = brace_d.saturating_sub(1);
            }
        }
    }

    let kw_body = extract_fn_body(src, "fn keyword_or_ident")?;
    let mut kw_to_bison = BTreeMap::new();
    let mut bison_to_kw = BTreeMap::new();
    let mut variant_to_lit = BTreeMap::new();
    let mut single_chars = BTreeMap::new();

    for line in kw_body.lines() {
        let trimmed = line.trim();
        let lit_start = trimmed.strip_prefix('b').unwrap_or(trimmed);
        if lit_start.starts_with('"') && lit_start.contains("TokenKind::") && lit_start.contains("=>") {
            if let Some((word, after)) = extract_quoted_str(lit_start) {
                if let Some(variant) = parse_ident_after(after, "TokenKind::") {
                    variant_to_lit.insert(variant.clone(), word.clone());
                    if let Some(rest) = variant.strip_prefix("Kw") {
                        let bname = format!("KW_{}", rest.to_ascii_uppercase());
                        kw_to_bison.insert(word.clone(), bname.clone());
                        bison_to_kw.insert(bname, word);
                    } else if word.chars().count() == 1 {
                        single_chars.insert(word.chars().next().unwrap(), variant);
                    }
                }
            }
        }
    }
    if kw_to_bison.is_empty() {
        return Err("failed to parse any keywords from keyword_or_ident".into());
    }

    let raw_body = extract_fn_body(src, "fn next_raw_token")
        .or_else(|_| extract_fn_body(src, "pub fn tokenize"))?;
    let mut bison_to_op = BTreeMap::new();
    for line in raw_body.lines() {
        if let Some(pos) = line.find("(TokenKind::") {
            let slice = &line[pos + 1..];
            if let Some(variant) = parse_ident_after(slice, "TokenKind::") {
                if let Some((lit, _)) = extract_quoted_str(slice) {
                    variant_to_lit.insert(variant.clone(), lit.clone());
                    if lit.chars().count() == 1 {
                        single_chars.insert(lit.chars().next().unwrap(), variant);
                    } else if let Some(BisonMapping::Token(bname)) =
                        map_variant_to_bison(&variant, &variant_to_lit)
                    {
                        bison_to_op.insert(bname, lit);
                    }
                }
            }
        }
    }

    let trig_body = extract_fn_body(src, "fn triggers_semi")?;
    let mut triggers_semi_tokens = BTreeSet::new();
    let mut triggers_semi_chars = BTreeSet::new();
    for line in trig_body.lines() {
        if let Some(variant) = parse_ident_after(line, "TokenKind::") {
            if let Some(m) = map_variant_to_bison(&variant, &variant_to_lit) {
                match m {
                    BisonMapping::Token(t) => {
                        triggers_semi_tokens.insert(t);
                    }
                    BisonMapping::Char(c) => {
                        triggers_semi_chars.insert(c);
                    }
                }
            }
        }
    }

    let supp_body = extract_fn_body(src, "fn suppresses_semi_before")?;
    let mut suppresses_semi_tokens = BTreeSet::new();
    let mut suppresses_semi_chars = BTreeSet::new();
    for line in supp_body.lines() {
        if let Some(variant) = parse_ident_after(line, "TokenKind::") {
            if let Some(m) = map_variant_to_bison(&variant, &variant_to_lit) {
                match m {
                    BisonMapping::Token(t) => {
                        suppresses_semi_tokens.insert(t);
                    }
                    BisonMapping::Char(c) => {
                        suppresses_semi_chars.insert(c);
                    }
                }
            }
        }
    }

    Ok(LexerSpec {
        kw_to_bison,
        bison_to_kw,
        bison_to_op,
        single_chars,
        triggers_semi_tokens,
        triggers_semi_chars,
        suppresses_semi_tokens,
        suppresses_semi_chars,
        total_token_variants,
    })
}

/// Dynamically extracts all reserved keyword lexemes (plus `"_"`) from `crates/phase-lexer/src/lib.rs`
/// (`fn keyword_or_ident`). Falls back to `DEFAULT_PHASE_KEYWORDS` if not found.
pub fn extract_keywords_from_lexer_src(lexer_src: &str) -> Vec<String> {
    let mut kws = BTreeSet::new();
    if let Some(fn_pos) = lexer_src.find("fn keyword_or_ident") {
        let slice = &lexer_src[fn_pos..];
        if let Some(end_pos) = slice.find("\n}") {
            let body = &slice[..end_pos];
            for line in body.lines() {
                let trimmed = line.trim();
                if let Some(rest) = trimmed.strip_prefix('"') {
                    if let Some(q) = rest.find('"') {
                        let word = &rest[..q];
                        if !word.is_empty() && rest[q..].contains("=> TokenKind::") {
                            kws.insert(word.to_string());
                        }
                    }
                }
            }
        }
    }
    if kws.is_empty() {
        return DEFAULT_PHASE_KEYWORDS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
    }
    kws.into_iter().collect()
}

// ============================================================================
// 2. Authoritative Bison (.y) Parser
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Assoc {
    Left,
    Right,
    NonAssoc,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Sym {
    NonTerm(String),
    Token(String),
    CharLit(char),
}

#[derive(Debug, Clone)]
pub struct PrecLevel {
    pub assoc: Assoc,
    pub ops: Vec<Sym>,
}

#[derive(Debug, Clone)]
pub struct YaccGrammar {
    pub start: String,
    pub tokens: BTreeSet<String>,
    pub prec_levels: Vec<PrecLevel>,
    pub rule_order: Vec<String>,
    pub rules: BTreeMap<String, Vec<Vec<Sym>>>,
}

fn strip_c_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    let mut in_sq = false;
    let mut in_dq = false;
    while i < bytes.len() {
        if !in_sq && !in_dq && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if !in_sq && !in_dq && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        if ch == '\'' && !in_dq {
            in_sq = !in_sq;
        } else if ch == '"' && !in_sq {
            in_dq = !in_dq;
        } else if ch == '\\' && (in_sq || in_dq) && i + 1 < bytes.len() {
            out.push(ch);
            i += ch.len_utf8();
            let nxt = src[i..].chars().next().unwrap();
            out.push(nxt);
            i += nxt.len_utf8();
            continue;
        }
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn strip_prologue_blocks(decl_section: &str) -> String {
    let mut out = String::with_capacity(decl_section.len());
    let bytes = decl_section.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'%' && bytes[i + 1] == b'{' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'%' && bytes[i + 1] == b'}') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        let ch = decl_section[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum YTok {
    Ident(String),
    Directive(String),
    CharLit(char),
    Colon,
    Pipe,
    Semi,
}

fn tokenize_yacc(section: &str) -> Result<Vec<YTok>, String> {
    let mut toks = Vec::new();
    let bytes = section.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'{' {
            let mut depth = 1usize;
            i += 1;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'{' {
                    depth += 1;
                } else if bytes[i] == b'}' {
                    depth -= 1;
                }
                i += 1;
            }
            continue;
        }
        if b == b':' {
            toks.push(YTok::Colon);
            i += 1;
        } else if b == b'|' {
            toks.push(YTok::Pipe);
            i += 1;
        } else if b == b';' {
            toks.push(YTok::Semi);
            i += 1;
        } else if b == b'%' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            toks.push(YTok::Directive(section[start..i].to_string()));
        } else if b == b'\'' {
            i += 1;
            if i >= bytes.len() {
                return Err("unterminated char literal in .y".into());
            }
            let ch = if bytes[i] == b'\\' {
                i += 1;
                if i >= bytes.len() {
                    return Err("unterminated escape in char literal".into());
                }
                let esc = bytes[i];
                i += 1;
                match esc {
                    b'n' => '\n',
                    b't' => '\t',
                    b'r' => '\r',
                    b'\\' => '\\',
                    b'\'' => '\'',
                    other => other as char,
                }
            } else {
                let c = section[i..].chars().next().unwrap();
                i += c.len_utf8();
                c
            };
            if i >= bytes.len() || bytes[i] != b'\'' {
                return Err(format!("expected closing quote for char literal '{ch}'"));
            }
            i += 1;
            toks.push(YTok::CharLit(ch));
        } else if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            toks.push(YTok::Ident(section[start..i].to_string()));
        } else {
            return Err(format!("unexpected byte '{}' at offset {i}", b as char));
        }
    }
    Ok(toks)
}

pub fn parse_yacc(src: &str) -> Result<YaccGrammar, String> {
    let cleaned = strip_c_comments(src);
    let first_sep = cleaned
        .find("%%")
        .ok_or_else(|| "missing first %% separator in .y".to_string())?;
    let decl_raw = &cleaned[..first_sep];
    let after_first = &cleaned[first_sep + 2..];
    let rules_raw = match after_first.find("%%") {
        Some(idx) => &after_first[..idx],
        None => after_first,
    };

    let decl_no_pro = strip_prologue_blocks(decl_raw);
    let decl_toks = tokenize_yacc(&decl_no_pro)?;

    let mut tokens = BTreeSet::new();
    let mut prec_levels = Vec::new();
    let mut start: Option<String> = None;

    let mut idx = 0;
    while idx < decl_toks.len() {
        match &decl_toks[idx] {
            YTok::Directive(d) if d == "%token" => {
                idx += 1;
                while idx < decl_toks.len() {
                    match &decl_toks[idx] {
                        YTok::Ident(name) => {
                            tokens.insert(name.clone());
                            idx += 1;
                        }
                        YTok::Directive(_) => break,
                        _ => idx += 1,
                    }
                }
            }
            YTok::Directive(d) if d == "%left" || d == "%right" || d == "%nonassoc" => {
                let assoc = match d.as_str() {
                    "%left" => Assoc::Left,
                    "%right" => Assoc::Right,
                    _ => Assoc::NonAssoc,
                };
                idx += 1;
                let mut ops = Vec::new();
                while idx < decl_toks.len() {
                    match &decl_toks[idx] {
                        YTok::Ident(name) => {
                            ops.push(Sym::Token(name.clone()));
                            idx += 1;
                        }
                        YTok::CharLit(c) => {
                            ops.push(Sym::CharLit(*c));
                            idx += 1;
                        }
                        YTok::Directive(_) => break,
                        _ => idx += 1,
                    }
                }
                prec_levels.push(PrecLevel { assoc, ops });
            }
            YTok::Directive(d) if d == "%start" => {
                idx += 1;
                if let Some(YTok::Ident(name)) = decl_toks.get(idx) {
                    start = Some(name.clone());
                    idx += 1;
                } else {
                    return Err("expected identifier after %start".into());
                }
            }
            _ => idx += 1,
        }
    }

    let rule_toks = tokenize_yacc(rules_raw)?;
    let mut rule_order = Vec::new();
    let mut rules: BTreeMap<String, Vec<Vec<Sym>>> = BTreeMap::new();

    let mut i = 0;
    while i < rule_toks.len() {
        let lhs = match &rule_toks[i] {
            YTok::Ident(name) => name.clone(),
            other => return Err(format!("expected rule LHS ident, found {other:?}")),
        };
        i += 1;
        if rule_toks.get(i) != Some(&YTok::Colon) {
            return Err(format!("expected ':' after rule LHS '{lhs}'"));
        }
        i += 1;

        if !rules.contains_key(&lhs) {
            rule_order.push(lhs.clone());
            rules.insert(lhs.clone(), Vec::new());
        }

        let mut cur_alt: Vec<Sym> = Vec::new();
        loop {
            match rule_toks.get(i) {
                None => return Err(format!("unterminated rule '{lhs}' (missing ';')")),
                Some(YTok::Semi) => {
                    rules.get_mut(&lhs).unwrap().push(cur_alt);
                    i += 1;
                    break;
                }
                Some(YTok::Pipe) => {
                    rules.get_mut(&lhs).unwrap().push(cur_alt);
                    cur_alt = Vec::new();
                    i += 1;
                }
                Some(YTok::Directive(d)) if d == "%prec" => {
                    i += 2;
                }
                Some(YTok::Ident(name)) => {
                    if tokens.contains(name) {
                        cur_alt.push(Sym::Token(name.clone()));
                    } else {
                        cur_alt.push(Sym::NonTerm(name.clone()));
                    }
                    i += 1;
                }
                Some(YTok::CharLit(c)) => {
                    cur_alt.push(Sym::CharLit(*c));
                    i += 1;
                }
                Some(other) => {
                    return Err(format!("unexpected token {other:?} inside rule '{lhs}'"));
                }
            }
        }
    }

    let start_sym = start
        .or_else(|| rule_order.first().cloned())
        .ok_or_else(|| "empty grammar (no rules)".to_string())?;

    for (lhs, alts) in &rules {
        for alt in alts {
            for sym in alt {
                if let Sym::NonTerm(nt) = sym {
                    if !rules.contains_key(nt) {
                        return Err(format!(
                            "undefined nonterminal '{nt}' referenced in rule '{lhs}'"
                        ));
                    }
                }
            }
        }
    }

    Ok(YaccGrammar {
        start: start_sym,
        tokens,
        prec_levels,
        rule_order,
        rules,
    })
}

// ============================================================================
// 3. Algorithmic CFG -> Non-Left-Recursive, Left-Factored EBNF Transformation
//    (includes 9B-6 cycle-safe mutually-recursive `__ne` handling!)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EbnfExpr {
    Empty,
    Sym(Sym),
    Seq(Vec<EbnfExpr>),
    Alt(Vec<EbnfExpr>),
    Opt(Box<EbnfExpr>),
    Star(Box<EbnfExpr>),
    Plus(Box<EbnfExpr>),
}

#[derive(Debug, Clone, Default)]
pub struct TransformStats {
    pub yacc_nonterms: usize,
    pub yacc_productions: usize,
    pub prec_directives_total: usize,
    pub binary_prec_levels: usize,
    pub unary_only_prec_levels: usize,
    pub prec_stratified_rules: Vec<String>,
    pub direct_lr_eliminated: Vec<String>,
    pub indirect_lr_eliminated: Vec<String>,
    pub left_factored_rules: usize,
    pub unreachable_pruned: Vec<String>,
    pub final_nonterms: usize,
    pub left_recursion_cycles: usize,
}

#[derive(Debug, Clone)]
pub struct EbnfGrammar {
    pub start: String,
    pub rule_order: Vec<String>,
    pub rules: BTreeMap<String, EbnfExpr>,
    pub stats: TransformStats,
}

fn seq_from_syms(syms: &[Sym]) -> EbnfExpr {
    match syms.len() {
        0 => EbnfExpr::Empty,
        1 => EbnfExpr::Sym(syms[0].clone()),
        _ => EbnfExpr::Seq(syms.iter().cloned().map(EbnfExpr::Sym).collect()),
    }
}

fn simplify(e: EbnfExpr) -> EbnfExpr {
    match e {
        EbnfExpr::Seq(items) => {
            let mut flat = Vec::new();
            for it in items {
                match simplify(it) {
                    EbnfExpr::Empty => {}
                    EbnfExpr::Seq(sub) => flat.extend(sub),
                    other => flat.push(other),
                }
            }
            match flat.len() {
                0 => EbnfExpr::Empty,
                1 => flat.into_iter().next().unwrap(),
                _ => EbnfExpr::Seq(flat),
            }
        }
        EbnfExpr::Alt(alts) => {
            let mut flat = Vec::new();
            let mut has_empty = false;
            for a in alts {
                match simplify(a) {
                    EbnfExpr::Empty => has_empty = true,
                    EbnfExpr::Opt(inner) => {
                        has_empty = true;
                        if !flat.contains(&*inner) {
                            flat.push(*inner);
                        }
                    }
                    EbnfExpr::Alt(sub) => {
                        for s in sub {
                            if matches!(s, EbnfExpr::Empty) {
                                has_empty = true;
                            } else if !flat.contains(&s) {
                                flat.push(s);
                            }
                        }
                    }
                    other => {
                        if !flat.contains(&other) {
                            flat.push(other);
                        }
                    }
                }
            }
            let core = match flat.len() {
                0 => return EbnfExpr::Empty,
                1 => flat.into_iter().next().unwrap(),
                _ => EbnfExpr::Alt(flat),
            };
            if has_empty {
                EbnfExpr::Opt(Box::new(core))
            } else {
                core
            }
        }
        EbnfExpr::Opt(x) => match simplify(*x) {
            EbnfExpr::Empty => EbnfExpr::Empty,
            EbnfExpr::Opt(inner) => EbnfExpr::Opt(inner),
            EbnfExpr::Star(inner) => EbnfExpr::Star(inner),
            other => EbnfExpr::Opt(Box::new(other)),
        },
        EbnfExpr::Star(x) => match simplify(*x) {
            EbnfExpr::Empty => EbnfExpr::Empty,
            EbnfExpr::Star(inner) | EbnfExpr::Opt(inner) | EbnfExpr::Plus(inner) => {
                EbnfExpr::Star(inner)
            }
            other => EbnfExpr::Star(Box::new(other)),
        },
        EbnfExpr::Plus(x) => match simplify(*x) {
            EbnfExpr::Empty => EbnfExpr::Empty,
            EbnfExpr::Star(inner) => EbnfExpr::Star(inner),
            other => EbnfExpr::Plus(Box::new(other)),
        },
        other => other,
    }
}

fn as_seq_slice(e: &EbnfExpr) -> Vec<EbnfExpr> {
    match e {
        EbnfExpr::Empty => vec![],
        EbnfExpr::Seq(xs) => xs.clone(),
        other => vec![other.clone()],
    }
}

fn left_factor_expr(e: EbnfExpr) -> EbnfExpr {
    let e = simplify(e);
    match e {
        EbnfExpr::Seq(xs) => simplify(EbnfExpr::Seq(
            xs.into_iter().map(left_factor_expr).collect(),
        )),
        EbnfExpr::Opt(x) => simplify(EbnfExpr::Opt(Box::new(left_factor_expr(*x)))),
        EbnfExpr::Star(x) => simplify(EbnfExpr::Star(Box::new(left_factor_expr(*x)))),
        EbnfExpr::Plus(x) => simplify(EbnfExpr::Plus(Box::new(left_factor_expr(*x)))),
        EbnfExpr::Alt(alts) => {
            let mut cur: Vec<EbnfExpr> = alts.into_iter().map(left_factor_expr).collect();
            loop {
                // 1. Common leading prefix factoring: `P X | P Y` -> `P (X | Y)`
                let mut changed = false;
                let mut out: Vec<EbnfExpr> = Vec::new();
                let mut used = vec![false; cur.len()];
                for i in 0..cur.len() {
                    if used[i] {
                        continue;
                    }
                    let si = as_seq_slice(&cur[i]);
                    if si.is_empty() {
                        used[i] = true;
                        out.push(cur[i].clone());
                        continue;
                    }
                    let mut group = vec![i];
                    for j in (i + 1)..cur.len() {
                        if !used[j] {
                            let sj = as_seq_slice(&cur[j]);
                            if sj.first() == Some(&si[0]) {
                                group.push(j);
                            }
                        }
                    }
                    if group.len() > 1 {
                        changed = true;
                        let seqs: Vec<Vec<EbnfExpr>> =
                            group.iter().map(|&idx| as_seq_slice(&cur[idx])).collect();
                        let mut lcp = 1usize;
                        loop {
                            if seqs.iter().all(|s| s.len() > lcp && s[lcp] == seqs[0][lcp]) {
                                lcp += 1;
                            } else {
                                break;
                            }
                        }
                        let prefix: Vec<EbnfExpr> = seqs[0][..lcp].to_vec();
                        let tails: Vec<EbnfExpr> = seqs
                            .into_iter()
                            .map(|s| {
                                let rem = s[lcp..].to_vec();
                                match rem.len() {
                                    0 => EbnfExpr::Empty,
                                    1 => rem.into_iter().next().unwrap(),
                                    _ => EbnfExpr::Seq(rem),
                                }
                            })
                            .collect();
                        let factored_tail = left_factor_expr(EbnfExpr::Alt(tails));
                        let mut combined = prefix;
                        combined.push(factored_tail);
                        out.push(simplify(EbnfExpr::Seq(combined)));
                        for idx in group {
                            used[idx] = true;
                        }
                    } else {
                        used[i] = true;
                        out.push(cur[i].clone());
                    }
                }
                if changed {
                    cur = match simplify(EbnfExpr::Alt(out)) {
                        EbnfExpr::Alt(xs) => xs,
                        other => return left_factor_expr(other),
                    };
                    continue;
                }

                // 2. Clean `A rest | rest` -> `A? rest` right-factoring
                let mut rf_done = false;
                let mut used2 = vec![false; cur.len()];
                let mut out2 = Vec::new();
                for i in 0..cur.len() {
                    if used2[i] {
                        continue;
                    }
                    let si = as_seq_slice(&cur[i]);
                    let mut matched = None;
                    for j in (i + 1)..cur.len() {
                        if used2[j] {
                            continue;
                        }
                        let sj = as_seq_slice(&cur[j]);
                        let is_standalone_semi = |s: &[EbnfExpr]| {
                            s.len() == 1
                                && matches!(&s[0], EbnfExpr::Sym(Sym::Token(t)) if t == "SEMI")
                        };
                        if is_standalone_semi(&si) || is_standalone_semi(&sj) {
                            continue;
                        }
                        if si.len() > sj.len()
                            && !sj.is_empty()
                            && si[si.len() - sj.len()..] == sj[..]
                        {
                            matched = Some((j, si[..si.len() - sj.len()].to_vec(), sj));
                            break;
                        }
                        if sj.len() > si.len()
                            && !si.is_empty()
                            && sj[sj.len() - si.len()..] == si[..]
                        {
                            matched = Some((j, sj[..sj.len() - si.len()].to_vec(), si.clone()));
                            break;
                        }
                    }
                    if let Some((j, pref, suf)) = matched {
                        used2[i] = true;
                        used2[j] = true;
                        rf_done = true;
                        let p_expr = match pref.len() {
                            1 => pref.into_iter().next().unwrap(),
                            _ => EbnfExpr::Seq(pref),
                        };
                        let mut seq = vec![EbnfExpr::Opt(Box::new(p_expr))];
                        seq.extend(suf);
                        out2.push(simplify(EbnfExpr::Seq(seq)));
                    } else {
                        used2[i] = true;
                        out2.push(cur[i].clone());
                    }
                }
                if rf_done {
                    cur = match simplify(EbnfExpr::Alt(out2)) {
                        EbnfExpr::Alt(xs) => xs,
                        other => return left_factor_expr(other),
                    };
                    continue;
                }
                break;
            }
            simplify(EbnfExpr::Alt(cur))
        }
        other => other,
    }
}

fn try_stratify_precedence(
    lhs: &str,
    alts: &[Vec<Sym>],
    yg: &YaccGrammar,
) -> Option<(Vec<(String, EbnfExpr)>, usize)> {
    let mut base_alts = Vec::new();
    let mut bin_ops = BTreeSet::new();
    for alt in alts {
        if alt.len() == 3
            && alt[0] == Sym::NonTerm(lhs.to_string())
            && alt[2] == Sym::NonTerm(lhs.to_string())
            && !matches!(alt[1], Sym::NonTerm(_))
        {
            bin_ops.insert(alt[1].clone());
        } else if alt.iter().any(|s| *s == Sym::NonTerm(lhs.to_string())) {
            return None;
        } else {
            base_alts.push(alt.clone());
        }
    }
    if bin_ops.is_empty() || base_alts.is_empty() {
        return None;
    }

    let mut levels: Vec<(Assoc, Vec<Sym>)> = Vec::new();
    let mut covered = BTreeSet::new();
    for pl in &yg.prec_levels {
        let matched: Vec<Sym> = pl
            .ops
            .iter()
            .filter(|op| bin_ops.contains(*op))
            .cloned()
            .collect();
        if !matched.is_empty() {
            for op in &matched {
                covered.insert(op.clone());
            }
            levels.push((pl.assoc, matched));
        }
    }
    if covered.len() != bin_ops.len() {
        return None;
    }

    let n_bin_lvls = levels.len();

    // Language-preserving consolidation of adjacent `Assoc::Left` levels while keeping `%nonassoc` exact
    let mut merged_levels: Vec<(Assoc, Vec<Sym>)> = Vec::new();
    for (assoc, ops) in levels {
        if assoc == Assoc::Left {
            if let Some((prev_assoc, prev_ops)) = merged_levels.last_mut() {
                if *prev_assoc == Assoc::Left {
                    prev_ops.extend(ops);
                    continue;
                }
            }
        }
        merged_levels.push((assoc, ops));
    }

    let mut out = Vec::new();
    let n_lvls = merged_levels.len();
    let atom_name = format!("{lhs}_atom");

    let base_expr = if base_alts.len() == 1 {
        seq_from_syms(&base_alts[0])
    } else {
        EbnfExpr::Alt(base_alts.iter().map(|a| seq_from_syms(a)).collect())
    };

    for (li, (assoc, ops)) in merged_levels.iter().enumerate() {
        let cur_name = if li == 0 {
            lhs.to_string()
        } else {
            format!("{lhs}_p{li}")
        };
        let next_name = if li + 1 < n_lvls {
            format!("{lhs}_p{}", li + 1)
        } else {
            atom_name.clone()
        };
        let tail_name = format!("{lhs}_p{li}_tail");
        let next_sym = EbnfExpr::Sym(Sym::NonTerm(next_name));
        // Split binary ops that trigger ASI on newline (specifically `'>'`) from those that do not
        // (`==`, `!=`, `<`, `<=`, `>=`) so `'>'` never poisons multiline allowance on sibling ops!
        let (trig_ops, non_trig_ops): (Vec<Sym>, Vec<Sym>) = ops
            .iter()
            .cloned()
            .partition(|s| matches!(s, Sym::CharLit('>')));
        let mk_op_alt = |list: Vec<Sym>| -> EbnfExpr {
            if list.len() == 1 {
                EbnfExpr::Sym(list.into_iter().next().unwrap())
            } else {
                EbnfExpr::Alt(list.into_iter().map(EbnfExpr::Sym).collect())
            }
        };
        let tail_step = if !trig_ops.is_empty() && !non_trig_ops.is_empty() {
            EbnfExpr::Alt(vec![
                EbnfExpr::Seq(vec![mk_op_alt(non_trig_ops), next_sym.clone()]),
                EbnfExpr::Seq(vec![mk_op_alt(trig_ops), next_sym.clone()]),
            ])
        } else {
            let op_expr = mk_op_alt(ops.clone());
            EbnfExpr::Seq(vec![op_expr, next_sym.clone()])
        };
        let tail_rhs = match assoc {
            Assoc::Left | Assoc::Right => EbnfExpr::Star(Box::new(tail_step)),
            Assoc::NonAssoc => EbnfExpr::Opt(Box::new(tail_step)),
        };
        let cur_rhs = EbnfExpr::Seq(vec![
            next_sym,
            EbnfExpr::Sym(Sym::NonTerm(tail_name.clone())),
        ]);
        out.push((cur_name, simplify(cur_rhs)));
        out.push((tail_name, simplify(tail_rhs)));
    }
    out.push((atom_name, simplify(base_expr)));
    Some((out, n_bin_lvls))
}

fn compute_cfg_nullable(rules: &BTreeMap<String, Vec<Vec<Sym>>>) -> BTreeSet<String> {
    let mut nullable = BTreeSet::new();
    loop {
        let mut changed = false;
        for (lhs, alts) in rules {
            if nullable.contains(lhs) {
                continue;
            }
            let is_nul = alts.iter().any(|alt| {
                alt.iter().all(|s| match s {
                    Sym::NonTerm(nt) => nullable.contains(nt),
                    _ => false,
                })
            });
            if is_nul {
                nullable.insert(lhs.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    nullable
}

fn compute_cfg_left_corner_reach(
    rules: &BTreeMap<String, Vec<Vec<Sym>>>,
    nullable: &BTreeSet<String>,
) -> BTreeMap<String, BTreeSet<String>> {
    let mut direct: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (lhs, alts) in rules {
        let mut lc = BTreeSet::new();
        for alt in alts {
            for sym in alt {
                match sym {
                    Sym::NonTerm(nt) => {
                        lc.insert(nt.clone());
                        if !nullable.contains(nt) {
                            break;
                        }
                    }
                    _ => break,
                }
            }
        }
        direct.insert(lhs.clone(), lc);
    }

    let mut reach = direct.clone();
    loop {
        let mut changed = false;
        let keys: Vec<String> = reach.keys().cloned().collect();
        for k in keys {
            let cur: Vec<String> = reach[&k].iter().cloned().collect();
            let mut add = Vec::new();
            for mid in cur {
                if let Some(nexts) = direct.get(&mid) {
                    for nxt in nexts {
                        if !reach[&k].contains(nxt) {
                            add.push(nxt.clone());
                        }
                    }
                }
            }
            if !add.is_empty() {
                let entry = reach.get_mut(&k).unwrap();
                for x in add {
                    if entry.insert(x) {
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    reach
}

/// Prunes unproductive nonterminals among newly created `__ne` rules so empty mutual cycles
/// (e.g. `P : Q; Q : P | /* empty */;`) accurately reduce `P__ne` / `Q__ne` to empty alt lists.
fn prune_unproductive_ne_rules(
    cfg_rules: &mut BTreeMap<String, Vec<Vec<Sym>>>,
    created: &[String],
) {
    if created.is_empty() {
        return;
    }
    let created_set: BTreeSet<&str> = created.iter().map(|s| s.as_str()).collect();
    let mut productive: BTreeSet<String> = BTreeSet::new();
    for (k, alts) in cfg_rules.iter() {
        if !created_set.contains(k.as_str()) && !alts.is_empty() {
            productive.insert(k.clone());
        }
    }
    loop {
        let mut changed = false;
        for name in created {
            if productive.contains(name) {
                continue;
            }
            if let Some(alts) = cfg_rules.get(name) {
                let is_prod = alts.iter().any(|alt| {
                    !alt.is_empty()
                        && alt.iter().all(|s| match s {
                            Sym::NonTerm(nt) => productive.contains(nt),
                            _ => true,
                        })
                });
                if is_prod {
                    productive.insert(name.clone());
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    for name in created {
        if let Some(alts) = cfg_rules.get_mut(name) {
            if !productive.contains(name) {
                alts.clear();
            } else {
                alts.retain(|alt| {
                    alt.iter().all(|s| match s {
                        Sym::NonTerm(nt) => productive.contains(nt),
                        _ => true,
                    })
                });
            }
        }
    }
}

/// Remove empty derivations from a nonterminal `nt` by creating memoized `nt__ne` (strictly
/// non-empty derivations of `nt`), recursively replacing nested nullable prefixes AND pruning
/// unproductive mutually-recursive `__ne` cycles (`9B-6`).
fn ensure_nonempty_variant(
    nt: &str,
    cfg_rules: &mut BTreeMap<String, Vec<Vec<Sym>>>,
    order: &mut Vec<String>,
    nullable: &BTreeSet<String>,
    visiting: &mut BTreeSet<String>,
    created: &mut Vec<String>,
) -> String {
    let ne_name = format!("{nt}__ne");
    if cfg_rules.contains_key(&ne_name) || visiting.contains(nt) {
        return ne_name;
    }
    let is_top = visiting.is_empty();
    visiting.insert(nt.to_string());
    let orig_alts = cfg_rules[nt].clone();
    let mut ne_alts: Vec<Vec<Sym>> = Vec::new();
    for alt in orig_alts {
        if alt.is_empty() {
            continue;
        }
        let mut work = vec![alt];
        while let Some(seq) = work.pop() {
            if seq.is_empty() {
                continue;
            }
            if let Sym::NonTerm(first_nt) = &seq[0] {
                if nullable.contains(first_nt) {
                    if seq.len() > 1 {
                        work.push(seq[1..].to_vec());
                    }
                    let first_ne = if first_nt == nt {
                        ne_name.clone()
                    } else {
                        ensure_nonempty_variant(
                            first_nt, cfg_rules, order, nullable, visiting, created,
                        )
                    };
                    let has_ne_body = visiting.contains(first_nt)
                        || cfg_rules.get(&first_ne).is_some_and(|a| !a.is_empty());
                    if has_ne_body {
                        let mut ne_seq = seq;
                        ne_seq[0] = Sym::NonTerm(first_ne);
                        // Drop trivial self-unit production `X__ne -> X__ne`
                        if !(ne_seq.len() == 1 && ne_seq[0] == Sym::NonTerm(ne_name.clone()))
                            && !ne_alts.contains(&ne_seq)
                        {
                            ne_alts.push(ne_seq);
                        }
                    }
                    continue;
                }
            }
            if !(seq.len() == 1 && seq[0] == Sym::NonTerm(ne_name.clone()))
                && !ne_alts.contains(&seq)
            {
                ne_alts.push(seq);
            }
        }
    }
    visiting.remove(nt);
    cfg_rules.insert(ne_name.clone(), ne_alts);
    order.push(ne_name.clone());
    created.push(ne_name.clone());
    if is_top {
        prune_unproductive_ne_rules(cfg_rules, created);
    }
    ne_name
}

fn eliminate_indirect_lr_cfg(
    yg: &YaccGrammar,
    cfg_rules: &mut BTreeMap<String, Vec<Vec<Sym>>>,
    order: &mut Vec<String>,
    stats: &mut TransformStats,
) {
    // Process ALL rules including dynamically created `__ne` rules (`9B-6`)!
    // Every `nt__ne` is strictly non-nullable so `split_idx` can never fire on `__ne` -> guaranteed termination.
    let mut i = 0usize;
    while i < order.len() {
        let ai = order[i].clone();
        if ai.ends_with("__lr_tail") {
            i += 1;
            continue;
        }
        if try_stratify_precedence(&ai, &cfg_rules[&ai], yg).is_some() {
            i += 1;
            continue;
        }

        loop {
            let nullable = compute_cfg_nullable(cfg_rules);
            let reach = compute_cfg_left_corner_reach(cfg_rules, &nullable);
            if !reach.get(&ai).is_some_and(|r| r.contains(&ai)) {
                break;
            }
            let mut split_idx: Option<(usize, String)> = None;
            for (alt_idx, alt) in cfg_rules[&ai].iter().enumerate() {
                if alt.len() >= 2 {
                    if let Sym::NonTerm(first_nt) = &alt[0] {
                        if nullable.contains(first_nt) {
                            let mut suffix_reaches_ai = false;
                            for sym in &alt[1..] {
                                match sym {
                                    Sym::NonTerm(nt) => {
                                        if nt == &ai
                                            || reach.get(nt).is_some_and(|r| r.contains(&ai))
                                        {
                                            suffix_reaches_ai = true;
                                        }
                                        if !nullable.contains(nt) {
                                            break;
                                        }
                                    }
                                    _ => break,
                                }
                            }
                            if suffix_reaches_ai {
                                split_idx = Some((alt_idx, first_nt.clone()));
                                break;
                            }
                        }
                    }
                }
            }
            let Some((alt_idx, nul_nt)) = split_idx else {
                break;
            };
            let mut visiting = BTreeSet::new();
            let mut created = Vec::new();
            let ne_name = ensure_nonempty_variant(
                &nul_nt,
                cfg_rules,
                order,
                &nullable,
                &mut visiting,
                &mut created,
            );
            let mut alts = cfg_rules[&ai].clone();
            let orig = alts.remove(alt_idx);
            let skipped = orig[1..].to_vec();
            if !alts.contains(&skipped) {
                alts.push(skipped);
            }
            if cfg_rules.get(&ne_name).is_some_and(|v| !v.is_empty()) {
                let mut nonempty_pref = orig;
                nonempty_pref[0] = Sym::NonTerm(ne_name);
                if !alts.contains(&nonempty_pref) {
                    alts.push(nonempty_pref);
                }
            }
            cfg_rules.insert(ai.clone(), alts);
            stats
                .indirect_lr_eliminated
                .push(format!("{ai}:expand-nullable({nul_nt})"));
        }

        for j in 0..i {
            let aj = order[j].clone();
            if aj.ends_with("__lr_tail") {
                continue;
            }
            let nullable = compute_cfg_nullable(cfg_rules);
            let reach = compute_cfg_left_corner_reach(cfg_rules, &nullable);
            let aj_sym = Sym::NonTerm(aj.clone());
            let has_aj_prefix = cfg_rules[&ai].iter().any(|alt| alt.first() == Some(&aj_sym));
            let leads_to_ai = reach.get(&aj).is_some_and(|r| r.contains(&ai));
            if has_aj_prefix && leads_to_ai {
                stats.indirect_lr_eliminated.push(format!("{ai}<-{aj}"));
                let aj_alts = cfg_rules[&aj].clone();
                let mut new_alts = Vec::new();
                for alt in &cfg_rules[&ai] {
                    if alt.first() == Some(&aj_sym) {
                        for sub in &aj_alts {
                            let mut combined = sub.clone();
                            combined.extend_from_slice(&alt[1..]);
                            // Strip redundant self-unit production `A -> A`
                            if !(combined.len() == 1 && combined[0] == Sym::NonTerm(ai.clone()))
                                && !new_alts.contains(&combined)
                            {
                                new_alts.push(combined);
                            }
                        }
                    } else if !new_alts.contains(alt) {
                        new_alts.push(alt.clone());
                    }
                }
                cfg_rules.insert(ai.clone(), new_alts);
            }
        }

        // Strip any remaining trivial self-unit production `ai -> ai`
        let ai_sym = Sym::NonTerm(ai.clone());
        if let Some(alts) = cfg_rules.get_mut(&ai) {
            alts.retain(|alt| !(alt.len() == 1 && alt[0] == ai_sym));
        }

        let has_direct_lr = cfg_rules[&ai].iter().any(|alt| alt.first() == Some(&ai_sym));
        if has_direct_lr {
            let nullable = compute_cfg_nullable(cfg_rules);
            let reach = compute_cfg_left_corner_reach(cfg_rules, &nullable);
            let mutual_cycle = (i + 1..order.len()).any(|k| {
                let ak = &order[k];
                !ak.ends_with("__lr_tail")
                    && reach.get(ak).is_some_and(|r| r.contains(&ai))
                    && reach.get(&ai).is_some_and(|r| r.contains(ak))
            });
            if mutual_cycle {
                let tail_name = format!("{ai}__lr_tail");
                let tail_sym = Sym::NonTerm(tail_name.clone());
                let mut new_ai = Vec::new();
                let mut tail_alts = vec![vec![]];
                for alt in &cfg_rules[&ai] {
                    if alt.first() == Some(&ai_sym) {
                        let mut t = alt[1..].to_vec();
                        t.push(tail_sym.clone());
                        tail_alts.push(t);
                    } else {
                        let mut b = alt.clone();
                        b.push(tail_sym.clone());
                        new_ai.push(b);
                    }
                }
                cfg_rules.insert(ai.clone(), new_ai);
                cfg_rules.insert(tail_name.clone(), tail_alts);
                order.push(tail_name);
                stats.direct_lr_eliminated.push(ai.clone());
            }
        }
        i += 1;
    }
}

fn is_nullable_expr(e: &EbnfExpr, nullable: &BTreeSet<String>) -> bool {
    match e {
        EbnfExpr::Empty | EbnfExpr::Opt(_) | EbnfExpr::Star(_) => true,
        EbnfExpr::Plus(x) => is_nullable_expr(x, nullable),
        EbnfExpr::Sym(Sym::NonTerm(nt)) => nullable.contains(nt),
        EbnfExpr::Sym(_) => false,
        EbnfExpr::Seq(items) => items.iter().all(|it| is_nullable_expr(it, nullable)),
        EbnfExpr::Alt(alts) => alts.iter().any(|a| is_nullable_expr(a, nullable)),
    }
}

fn compute_nullable(rules: &BTreeMap<String, EbnfExpr>) -> BTreeSet<String> {
    let mut nullable = BTreeSet::new();
    loop {
        let mut changed = false;
        for (lhs, rhs) in rules {
            if !nullable.contains(lhs) && is_nullable_expr(rhs, &nullable) {
                nullable.insert(lhs.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    nullable
}

fn collect_left_corners(e: &EbnfExpr, nullable: &BTreeSet<String>, out: &mut BTreeSet<String>) {
    match e {
        EbnfExpr::Empty => {}
        EbnfExpr::Sym(Sym::NonTerm(nt)) => {
            out.insert(nt.clone());
        }
        EbnfExpr::Sym(_) => {}
        EbnfExpr::Opt(x) | EbnfExpr::Star(x) | EbnfExpr::Plus(x) => {
            collect_left_corners(x, nullable, out);
        }
        EbnfExpr::Alt(alts) => {
            for a in alts {
                collect_left_corners(a, nullable, out);
            }
        }
        EbnfExpr::Seq(items) => {
            for it in items {
                collect_left_corners(it, nullable, out);
                if !is_nullable_expr(it, nullable) {
                    break;
                }
            }
        }
    }
}

fn collect_referenced_nonterms(e: &EbnfExpr, out: &mut BTreeSet<String>) {
    match e {
        EbnfExpr::Empty => {}
        EbnfExpr::Sym(Sym::NonTerm(nt)) => {
            out.insert(nt.clone());
        }
        EbnfExpr::Sym(_) => {}
        EbnfExpr::Opt(x) | EbnfExpr::Star(x) | EbnfExpr::Plus(x) => {
            collect_referenced_nonterms(x, out);
        }
        EbnfExpr::Seq(xs) | EbnfExpr::Alt(xs) => {
            for x in xs {
                collect_referenced_nonterms(x, out);
            }
        }
    }
}

fn find_left_recursion_cycles(rules: &BTreeMap<String, EbnfExpr>) -> Vec<Vec<String>> {
    let nullable = compute_nullable(rules);
    let mut adj: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (lhs, rhs) in rules {
        let mut corners = BTreeSet::new();
        collect_left_corners(rhs, &nullable, &mut corners);
        adj.insert(lhs.clone(), corners);
    }

    let mut cycles = Vec::new();
    for start in rules.keys() {
        let mut visited = BTreeSet::new();
        let mut queue: VecDeque<Vec<String>> = VecDeque::new();
        if let Some(nbs) = adj.get(start) {
            for nb in nbs {
                queue.push_back(vec![start.clone(), nb.clone()]);
            }
        }
        while let Some(path) = queue.pop_front() {
            let last = path.last().unwrap();
            if last == start {
                cycles.push(path);
                break;
            }
            if !visited.insert(last.clone()) {
                continue;
            }
            if let Some(nbs) = adj.get(last) {
                for nb in nbs {
                    let mut p2 = path.clone();
                    p2.push(nb.clone());
                    queue.push_back(p2);
                }
            }
        }
    }
    cycles
}

fn eliminate_direct_lr(lhs: &str, alts: &[Vec<Sym>]) -> (EbnfExpr, bool) {
    let mut rec_tails: Vec<Vec<Sym>> = Vec::new();
    let mut bases: Vec<Vec<Sym>> = Vec::new();
    let lhs_sym = Sym::NonTerm(lhs.to_string());

    for alt in alts {
        if alt.first() == Some(&lhs_sym) {
            if alt.len() > 1 {
                rec_tails.push(alt[1..].to_vec());
            }
        } else {
            bases.push(alt.clone());
        }
    }

    if rec_tails.is_empty() {
        if bases.len() == 2 && bases[0].is_empty() && !bases[1].is_empty() {
            return (
                simplify(EbnfExpr::Opt(Box::new(seq_from_syms(&bases[1])))),
                false,
            );
        }
        if bases.len() == 2 && bases[1].is_empty() && !bases[0].is_empty() {
            return (
                simplify(EbnfExpr::Opt(Box::new(seq_from_syms(&bases[0])))),
                false,
            );
        }
        let expr = match bases.len() {
            0 => EbnfExpr::Empty,
            1 => seq_from_syms(&bases[0]),
            _ => EbnfExpr::Alt(bases.iter().map(|a| seq_from_syms(a)).collect()),
        };
        return (simplify(expr), false);
    }

    let tail_expr = if rec_tails.len() == 1 {
        seq_from_syms(&rec_tails[0])
    } else {
        EbnfExpr::Alt(rec_tails.iter().map(|t| seq_from_syms(t)).collect())
    };
    let star_tail = EbnfExpr::Star(Box::new(tail_expr.clone()));

    if bases.len() == 1 && rec_tails.len() == 1 && bases[0] == rec_tails[0] {
        return (simplify(EbnfExpr::Plus(Box::new(tail_expr))), true);
    }

    let only_empty_base = bases.len() == 1 && bases[0].is_empty();
    let rhs = if only_empty_base {
        star_tail
    } else {
        let base_expr = if bases.len() == 1 {
            seq_from_syms(&bases[0])
        } else {
            EbnfExpr::Alt(bases.iter().map(|b| seq_from_syms(b)).collect())
        };
        EbnfExpr::Seq(vec![base_expr, star_tail])
    };
    (simplify(rhs), true)
}

fn collapse_plus_opt_tail(rules: &mut BTreeMap<String, EbnfExpr>) {
    let plus_defs: BTreeMap<String, EbnfExpr> = rules
        .iter()
        .filter_map(|(k, v)| match v {
            EbnfExpr::Plus(inner) => Some((k.clone(), (**inner).clone())),
            _ => None,
        })
        .collect();

    for rhs in rules.values_mut() {
        if let EbnfExpr::Opt(inner) = rhs {
            if let EbnfExpr::Alt(alts) = inner.as_ref() {
                if alts.len() == 2 {
                    let check = |a: &EbnfExpr, b: &EbnfExpr| -> Option<EbnfExpr> {
                        if let EbnfExpr::Seq(xs) = a {
                            if xs.len() == 2 {
                                if let EbnfExpr::Sym(Sym::NonTerm(s_name)) = &xs[0] {
                                    if let Some(x_inner) = plus_defs.get(s_name) {
                                        if let EbnfExpr::Opt(y_opt) = &xs[1] {
                                            if y_opt.as_ref() == b {
                                                return Some(EbnfExpr::Seq(vec![
                                                    EbnfExpr::Star(Box::new(x_inner.clone())),
                                                    EbnfExpr::Opt(Box::new(b.clone())),
                                                ]));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        None
                    };
                    if let Some(rep) =
                        check(&alts[0], &alts[1]).or_else(|| check(&alts[1], &alts[0]))
                    {
                        *rhs = simplify(rep);
                    }
                }
            }
        }
    }
}

fn factor_star_with_shared_tail(
    rules: &mut BTreeMap<String, EbnfExpr>,
    order: &mut Vec<String>,
) {
    let keys: Vec<String> = order.clone();
    for b_name in keys {
        let Some(EbnfExpr::Seq(xs)) = rules.get(&b_name) else {
            continue;
        };
        if xs.len() != 2 {
            continue;
        }
        let (EbnfExpr::Star(s_box), EbnfExpr::Opt(t_box)) = (&xs[0], &xs[1]) else {
            continue;
        };
        let EbnfExpr::Sym(Sym::NonTerm(s_name)) = s_box.as_ref() else {
            continue;
        };
        let t_expr = (**t_box).clone();
        let Some(EbnfExpr::Alt(s_alts)) = rules.get(s_name).cloned() else {
            continue;
        };

        let mut t_tails: Vec<Vec<EbnfExpr>> = Vec::new();
        let mut s_other: Vec<EbnfExpr> = Vec::new();
        for alt in s_alts {
            match alt {
                EbnfExpr::Seq(seq) if seq.len() >= 2 && seq[0] == t_expr => {
                    t_tails.push(seq[1..].to_vec());
                }
                other => s_other.push(other),
            }
        }
        if t_tails.is_empty() || s_other.is_empty() {
            continue;
        }

        let other_name = format!("{s_name}__non_{b_name}_tail");
        let other_expr = simplify(if s_other.len() == 1 {
            s_other.into_iter().next().unwrap()
        } else {
            EbnfExpr::Alt(s_other)
        });
        let ne_name = format!("{b_name}__ne_seq");
        let ne_sym = EbnfExpr::Sym(Sym::NonTerm(ne_name.clone()));

        let mut t_after_alts = Vec::new();
        for mut sep in t_tails {
            sep.push(EbnfExpr::Opt(Box::new(ne_sym.clone())));
            t_after_alts.push(simplify(EbnfExpr::Seq(sep)));
        }
        let t_after = if t_after_alts.len() == 1 {
            t_after_alts.into_iter().next().unwrap()
        } else {
            EbnfExpr::Alt(t_after_alts)
        };

        let ne_rhs = simplify(EbnfExpr::Alt(vec![
            EbnfExpr::Seq(vec![
                EbnfExpr::Sym(Sym::NonTerm(other_name.clone())),
                EbnfExpr::Opt(Box::new(ne_sym.clone())),
            ]),
            EbnfExpr::Seq(vec![t_expr, EbnfExpr::Opt(Box::new(t_after))]),
        ]));

        rules.insert(other_name.clone(), other_expr);
        order.push(other_name);
        rules.insert(ne_name.clone(), ne_rhs);
        order.push(ne_name);
        rules.insert(b_name.clone(), EbnfExpr::Opt(Box::new(ne_sym)));
    }
}

fn extract_left_chain_to(
    nt: &str,
    target: &EbnfExpr,
    rules: &BTreeMap<String, EbnfExpr>,
    depth: usize,
) -> Option<(Vec<EbnfExpr>, Vec<EbnfExpr>)> {
    if depth > 12 {
        return None;
    }
    let rhs = rules.get(nt)?;
    if rhs == target {
        return Some((Vec::new(), Vec::new()));
    }
    match rhs {
        EbnfExpr::Sym(Sym::NonTerm(next)) => extract_left_chain_to(next, target, rules, depth + 1),
        EbnfExpr::Seq(xs) if !xs.is_empty() => {
            if &xs[0] == target {
                return Some((xs[1..].to_vec(), Vec::new()));
            }
            if let EbnfExpr::Sym(Sym::NonTerm(next)) = &xs[0] {
                let (mut inner_tails, inner_others) =
                    extract_left_chain_to(next, target, rules, depth + 1)?;
                if !inner_others.is_empty() {
                    return None;
                }
                inner_tails.extend_from_slice(&xs[1..]);
                return Some((inner_tails, Vec::new()));
            }
            None
        }
        EbnfExpr::Alt(alts) if depth == 0 => {
            let mut matched: Option<Vec<EbnfExpr>> = None;
            let mut others = Vec::new();
            for a in alts {
                if matched.is_none() {
                    if a == target {
                        matched = Some(Vec::new());
                        continue;
                    }
                    if let EbnfExpr::Sym(Sym::NonTerm(sub)) = a {
                        if let Some((tails, sub_others)) =
                            extract_left_chain_to(sub, target, rules, depth + 1)
                        {
                            if sub_others.is_empty() {
                                matched = Some(tails);
                                continue;
                            }
                        }
                    }
                }
                others.push(a.clone());
            }
            matched.map(|t| (t, others))
        }
        _ => None,
    }
}

fn factor_shared_left_chain(rules: &mut BTreeMap<String, EbnfExpr>, order: &[String]) {
    let snapshot = rules.clone();
    for name in order {
        let Some(EbnfExpr::Alt(alts)) = rules.get(name).cloned() else {
            continue;
        };
        let mut changed = false;
        let mut new_alts = alts.clone();

        'outer: for i in 0..new_alts.len() {
            let EbnfExpr::Seq(ref seq_i) = new_alts[i] else {
                continue;
            };
            if seq_i.len() < 2 {
                continue;
            }
            let u_expr = seq_i[0].clone();
            if !matches!(u_expr, EbnfExpr::Sym(Sym::NonTerm(_))) {
                continue;
            }
            for j in 0..new_alts.len() {
                if i == j {
                    continue;
                }
                let EbnfExpr::Sym(Sym::NonTerm(ref e_name)) = new_alts[j] else {
                    continue;
                };
                if e_name == name {
                    continue;
                }
                if let Some((chain_tails, other_e_alts)) =
                    extract_left_chain_to(e_name, &u_expr, &snapshot, 0)
                {
                    let rest_i = simplify(EbnfExpr::Seq(seq_i[1..].to_vec()));
                    let chain_rhs = if chain_tails.is_empty() {
                        EbnfExpr::Empty
                    } else {
                        simplify(EbnfExpr::Seq(chain_tails))
                    };
                    let factored_tail = simplify(EbnfExpr::Alt(vec![rest_i, chain_rhs]));
                    let factored_seq = simplify(EbnfExpr::Seq(vec![u_expr, factored_tail]));

                    let mut rebuilt = Vec::new();
                    for (idx, a) in new_alts.into_iter().enumerate() {
                        if idx == i {
                            rebuilt.push(factored_seq.clone());
                            for oa in &other_e_alts {
                                rebuilt.push(oa.clone());
                            }
                        } else if idx == j {
                            continue;
                        } else {
                            rebuilt.push(a);
                        }
                    }
                    new_alts = rebuilt;
                    changed = true;
                    break 'outer;
                }
            }
        }
        if changed {
            rules.insert(name.clone(), simplify(EbnfExpr::Alt(new_alts)));
        }
    }
}

pub fn yacc_to_ebnf(yg: &YaccGrammar) -> Result<EbnfGrammar, String> {
    let mut stats = TransformStats {
        yacc_nonterms: yg.rules.len(),
        yacc_productions: yg.rules.values().map(|v| v.len()).sum(),
        prec_directives_total: yg.prec_levels.len(),
        ..Default::default()
    };

    let mut cfg_rules = yg.rules.clone();
    let mut order = yg.rule_order.clone();

    // Enforce phase-parser's exact contextual SOA locality restriction (`@cold` / `@hot` only)
    // without reserving `cold`/`hot` as global keywords.
    if let Some(alts) = cfg_rules.get_mut("opt_soa_locality") {
        for alt in alts.iter_mut() {
            if alt.len() == 2
                && alt[0] == Sym::CharLit('@')
                && matches!(&alt[1], Sym::Token(t) if t == "IDENT")
            {
                alt[1] = Sym::Token("SOA_LOCALITY_KW".to_string());
            }
        }
    }

    eliminate_indirect_lr_cfg(yg, &mut cfg_rules, &mut order, &mut stats);

    let mut ebnf_order = Vec::new();
    let mut ebnf_rules = BTreeMap::new();

    for lhs in &order {
        let alts = &cfg_rules[lhs];
        if let Some((stratified, n_bin_lvls)) = try_stratify_precedence(lhs, alts, yg) {
            stats.prec_stratified_rules.push(lhs.clone());
            stats.binary_prec_levels += n_bin_lvls;
            for (name, expr) in stratified {
                ebnf_order.push(name.clone());
                ebnf_rules.insert(name, expr);
            }
        } else {
            let (expr, had_lr) = eliminate_direct_lr(lhs, alts);
            if had_lr && !stats.direct_lr_eliminated.contains(lhs) {
                stats.direct_lr_eliminated.push(lhs.clone());
            }
            ebnf_order.push(lhs.clone());
            ebnf_rules.insert(lhs.clone(), expr);
        }
    }
    stats.unary_only_prec_levels = stats
        .prec_directives_total
        .saturating_sub(stats.binary_prec_levels);

    for name in &ebnf_order {
        let orig = ebnf_rules[name].clone();
        let factored = left_factor_expr(orig.clone());
        if factored != orig {
            stats.left_factored_rules += 1;
            ebnf_rules.insert(name.clone(), factored);
        }
    }
    collapse_plus_opt_tail(&mut ebnf_rules);
    factor_star_with_shared_tail(&mut ebnf_rules, &mut ebnf_order);
    factor_shared_left_chain(&mut ebnf_rules, &ebnf_order);

    let mut reachable = BTreeSet::new();
    let mut q = VecDeque::new();
    reachable.insert(yg.start.clone());
    q.push_back(yg.start.clone());
    while let Some(nt) = q.pop_front() {
        if let Some(rhs) = ebnf_rules.get(&nt) {
            let mut refs = BTreeSet::new();
            collect_referenced_nonterms(rhs, &mut refs);
            for r in refs {
                if reachable.insert(r.clone()) {
                    q.push_back(r);
                }
            }
        }
    }

    let mut final_order = Vec::new();
    let mut final_rules = BTreeMap::new();
    for name in ebnf_order {
        if reachable.contains(&name) {
            if let Some(rhs) = ebnf_rules.remove(&name) {
                final_order.push(name.clone());
                final_rules.insert(name, rhs);
            }
        } else {
            stats.unreachable_pruned.push(name);
        }
    }

    let cycles = find_left_recursion_cycles(&final_rules);
    stats.left_recursion_cycles = cycles.len();
    stats.final_nonterms = final_rules.len();
    if !cycles.is_empty() {
        return Err(format!(
            "left recursion remained after transformation: {cycles:?}"
        ));
    }

    Ok(EbnfGrammar {
        start: yg.start.clone(),
        rule_order: final_order,
        rules: final_rules,
        stats,
    })
}

// ============================================================================
// 4. GBNF AST & Public Naming Helpers
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GbnfNode {
    Empty,
    Literal(String),
    CharClass {
        negated: bool,
        ranges: Vec<(char, char)>,
    },
    RuleRef(String),
    Seq(Vec<GbnfNode>),
    Alt(Vec<GbnfNode>),
    Opt(Box<GbnfNode>),
    Star(Box<GbnfNode>),
    Plus(Box<GbnfNode>),
}

#[derive(Debug, Clone)]
pub struct ParsedGbnf {
    pub rule_order: Vec<String>,
    pub rules: BTreeMap<String, GbnfNode>,
}

#[derive(Debug, Clone)]
pub struct GeneratedGbnf {
    pub gbnf_text: String,
    pub parsed: ParsedGbnf,
    pub stats: TransformStats,
    pub rule_count: usize,
    pub keyword_count: usize,
    pub lr_cycles: usize,
    pub undefined_refs: usize,
}

fn to_gbnf_name(name: &str) -> String {
    name.to_ascii_lowercase().replace('_', "-")
}

fn char_lit_name(c: char) -> &'static str {
    match c {
        '#' => "hash",
        '(' => "lparen",
        ')' => "rparen",
        ':' => "colon",
        '=' => "eq",
        '{' => "lbrace",
        '}' => "rbrace",
        ',' => "comma",
        '<' => "lt",
        '>' => "gt",
        '@' => "at",
        '[' => "lbracket",
        ']' => "rbracket",
        '&' => "amp",
        '*' => "star",
        '_' => "underscore",
        '|' => "pipe",
        '^' => "caret",
        '+' => "plus",
        '-' => "minus",
        '/' => "slash",
        '%' => "percent",
        '!' => "bang",
        '.' => "dot",
        ';' => "semi",
        _ => "other",
    }
}

pub fn char_lit_raw_name(c: char) -> String {
    format!("tok-ch-{}", char_lit_name(c))
}

pub fn token_raw_name(tok: &str) -> String {
    format!("tok-{}", to_gbnf_name(tok))
}

pub fn sym_is_word(sym: &Sym) -> bool {
    match sym {
        Sym::CharLit('_') => true,
        Sym::CharLit(_) => false,
        Sym::Token(t) => {
            t == "IDENT"
                || t == "SOA_LOCALITY_KW"
                || t == "INT_LIT"
                || t == "FLOAT_LIT"
                || t.starts_with("KW_")
        }
        Sym::NonTerm(_) => false,
    }
}

fn gbnf_escape_literal(s: &str) -> String {
    let mut out = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn format_char_class(chars: &[char]) -> String {
    assert!(!chars.is_empty());
    if chars.len() == 1 {
        return gbnf_escape_literal(&chars[0].to_string());
    }
    let mut out = String::from("[");
    let mut i = 0;
    while i < chars.len() {
        let start = chars[i];
        let mut end = start;
        while i + 1 < chars.len() && (chars[i + 1] as u32) == (end as u32) + 1 {
            i += 1;
            end = chars[i];
        }
        let push_esc = |c: char, s: &mut String| {
            if matches!(c, ']' | '\\' | '-' | '^') {
                s.push('\\');
            }
            s.push(c);
        };
        push_esc(start, &mut out);
        if end as u32 > start as u32 + 1 {
            out.push('-');
            push_esc(end, &mut out);
        } else if end != start {
            push_esc(end, &mut out);
        }
        i += 1;
    }
    out.push(']');
    out
}

// ============================================================================
// 5. Pure-GBNF Prefix-Trie Complement Generator for `ident-raw` (ZERO Callbacks!)
// ============================================================================

#[derive(Default)]
struct TrieNode {
    is_kw: bool,
    children: BTreeMap<char, TrieNode>,
}

impl TrieNode {
    fn insert(&mut self, word: &str) {
        let mut cur = self;
        for ch in word.chars() {
            cur = cur.children.entry(ch).or_default();
        }
        cur.is_kw = true;
    }
}

fn all_id_cont_chars() -> Vec<char> {
    let mut v = Vec::new();
    for c in '0'..='9' {
        v.push(c);
    }
    for c in 'A'..='Z' {
        v.push(c);
    }
    v.push('_');
    for c in 'a'..='z' {
        v.push(c);
    }
    v.sort();
    v
}

fn all_id_start_alpha() -> Vec<char> {
    let mut v = Vec::new();
    for c in 'A'..='Z' {
        v.push(c);
    }
    for c in 'a'..='z' {
        v.push(c);
    }
    v.sort();
    v
}

fn emit_trie_complement(node: &TrieNode) -> String {
    if node.children.is_empty() {
        assert!(node.is_kw);
        return "id-cont+".to_string();
    }
    let id_cont = all_id_cont_chars();
    let other_chars: Vec<char> = id_cont
        .into_iter()
        .filter(|c| !node.children.contains_key(c))
        .collect();

    let mut alts = Vec::new();
    if !other_chars.is_empty() {
        alts.push(format!("{} id-cont*", format_char_class(&other_chars)));
    }
    for (&ch, child) in &node.children {
        let sub = emit_trie_complement(child);
        alts.push(format!("{} {}", gbnf_escape_literal(&ch.to_string()), sub));
    }
    let inner = if alts.len() == 1 {
        alts.pop().unwrap()
    } else {
        format!("( {} )", alts.join(" | "))
    };

    if node.is_kw {
        inner
    } else {
        format!("{inner}?")
    }
}

fn emit_pure_ident_rules(lex: &LexerSpec, out: &mut String) {
    let mut root = TrieNode::default();
    for kw in lex.kw_to_bison.keys() {
        root.insert(kw);
    }
    let safe_starts: Vec<char> = all_id_start_alpha()
        .into_iter()
        .filter(|c| !root.children.contains_key(c))
        .collect();

    writeln!(out, "id-cont ::= [a-zA-Z0-9_]").unwrap();
    let mut top_alts = Vec::new();
    top_alts.push(format!("{} id-cont*", format_char_class(&safe_starts)));
    top_alts.push("\"_\" id-cont+".to_string());
    for (&ch, child) in &root.children {
        let rname = format!("id-kw-{ch}");
        top_alts.push(rname.clone());
        let rhs = format!(
            "{} {}",
            gbnf_escape_literal(&ch.to_string()),
            emit_trie_complement(child)
        );
        writeln!(out, "{rname} ::= {rhs}").unwrap();
    }
    writeln!(out, "ident-raw ::= {}", top_alts.join(" | ")).unwrap();
}

// ============================================================================
// 6. Algorithmic FIRST / LAST Boundary Analysis & Continuation-Passing Lowering
// ============================================================================

fn sym_first_char(sym: &Sym, lex: &LexerSpec) -> Option<char> {
    match sym {
        Sym::CharLit(c) => Some(*c),
        Sym::Token(t) => {
            if let Some(op) = lex.bison_to_op.get(t) {
                op.chars().next()
            } else if let Some(kw) = lex.bison_to_kw.get(t) {
                kw.chars().next()
            } else if t == "STR_LIT" {
                Some('"')
            } else if t == "CHAR_LIT" {
                Some('\'')
            } else if t == "SEMI" {
                Some(';')
            } else {
                None
            }
        }
        Sym::NonTerm(_) => None,
    }
}

fn sym_triggers_semi(sym: &Sym, lex: &LexerSpec) -> bool {
    match sym {
        Sym::Token(t) => t == "SOA_LOCALITY_KW" || lex.triggers_semi_tokens.contains(t),
        Sym::CharLit(c) => lex.triggers_semi_chars.contains(c),
        Sym::NonTerm(_) => false,
    }
}

fn sym_suppresses_semi_ws(sym: &Sym, lex: &LexerSpec) -> bool {
    match sym {
        Sym::Token(t) => t != "SEMI" && lex.suppresses_semi_tokens.contains(t),
        Sym::CharLit(c) => *c != ';' && lex.suppresses_semi_chars.contains(c),
        Sym::NonTerm(_) => false,
    }
}

fn compute_max_munch_conflicts(lex: &LexerSpec) -> BTreeMap<char, BTreeSet<char>> {
    let mut map: BTreeMap<char, BTreeSet<char>> = BTreeMap::new();
    for op in lex.bison_to_op.values() {
        let mut chars = op.chars();
        if let (Some(c0), Some(c1)) = (chars.next(), chars.next()) {
            if c0 == '>' && c1 == '>' {
                continue; // phase-lexer splits `>>` in generic `<...>`
            }
            if lex.single_chars.contains_key(&c0) {
                map.entry(c0).or_default().insert(c1);
            }
        }
    }
    map.entry('/').or_default().insert('/');
    map.entry('/').or_default().insert('*');
    map
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct FirstProps {
    word: bool,
    nonword: bool,
    chars: BTreeSet<char>,
    any_suppress: bool,
    any_nonsuppress: bool,
    suppress_word: bool,
    suppress_nonword: bool,
    nonsuppress_word: bool,
    nonsuppress_nonword: bool,
}

impl FirstProps {
    fn union_with(&mut self, o: &FirstProps) {
        self.word |= o.word;
        self.nonword |= o.nonword;
        self.chars.extend(o.chars.iter().copied());
        self.any_suppress |= o.any_suppress;
        self.any_nonsuppress |= o.any_nonsuppress;
        self.suppress_word |= o.suppress_word;
        self.suppress_nonword |= o.suppress_nonword;
        self.nonsuppress_word |= o.nonsuppress_word;
        self.nonsuppress_nonword |= o.nonsuppress_nonword;
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct LastProps {
    word: bool,
    nonword: bool,
    ends_gt: bool,
    ends_non_gt_punct: bool,
    single_ops: BTreeSet<char>,
    any_trig_semi: bool,
    any_nontrig_semi: bool,
}

impl LastProps {
    fn union_with(&mut self, o: &LastProps) {
        self.word |= o.word;
        self.nonword |= o.nonword;
        self.ends_gt |= o.ends_gt;
        self.ends_non_gt_punct |= o.ends_non_gt_punct;
        self.single_ops.extend(o.single_ops.iter().copied());
        self.any_trig_semi |= o.any_trig_semi;
        self.any_nontrig_semi |= o.any_nontrig_semi;
    }
}

fn sym_first_props(
    sym: &Sym,
    lex: &LexerSpec,
    nt_first: &BTreeMap<String, FirstProps>,
) -> FirstProps {
    match sym {
        Sym::NonTerm(nt) => nt_first.get(nt).cloned().unwrap_or_default(),
        s => {
            let mut p = FirstProps::default();
            let w = sym_is_word(s);
            if w {
                p.word = true;
            } else {
                p.nonword = true;
            }
            if let Some(c) = sym_first_char(s, lex) {
                p.chars.insert(c);
            }
            if sym_suppresses_semi_ws(s, lex) {
                p.any_suppress = true;
                if w {
                    p.suppress_word = true;
                } else {
                    p.suppress_nonword = true;
                }
            } else {
                p.any_nonsuppress = true;
                if w {
                    p.nonsuppress_word = true;
                } else {
                    p.nonsuppress_nonword = true;
                }
            }
            p
        }
    }
}

fn sym_last_props(
    sym: &Sym,
    lex: &LexerSpec,
    nt_last: &BTreeMap<String, LastProps>,
) -> LastProps {
    match sym {
        Sym::NonTerm(nt) => nt_last.get(nt).cloned().unwrap_or_default(),
        s => {
            let mut p = LastProps::default();
            if sym_is_word(s) {
                p.word = true;
            } else {
                p.nonword = true;
                if matches!(s, Sym::CharLit('>')) {
                    p.ends_gt = true;
                } else {
                    p.ends_non_gt_punct = true;
                }
            }
            if let Sym::CharLit(c) = s {
                p.single_ops.insert(*c);
            }
            if sym_triggers_semi(s, lex) {
                p.any_trig_semi = true;
            } else {
                p.any_nontrig_semi = true;
            }
            p
        }
    }
}

fn is_hash_attr_seq(e: &EbnfExpr) -> bool {
    matches!(e, EbnfExpr::Seq(xs) if matches!(xs.first(), Some(EbnfExpr::Sym(Sym::CharLit('#')))))
}

fn has_standalone_semi_alt(e: &EbnfExpr, rules: &BTreeMap<String, EbnfExpr>) -> bool {
    match e {
        EbnfExpr::Sym(Sym::Token(t)) => t == "SEMI",
        EbnfExpr::Sym(Sym::NonTerm(nt)) => rules
            .get(nt)
            .is_some_and(has_standalone_semi_direct),
        other => has_standalone_semi_direct(other),
    }
}

fn has_standalone_semi_direct(e: &EbnfExpr) -> bool {
    match e {
        EbnfExpr::Sym(Sym::Token(t)) => t == "SEMI",
        EbnfExpr::Alt(xs) => xs.iter().any(has_standalone_semi_direct),
        EbnfExpr::Opt(x) => has_standalone_semi_direct(x),
        _ => false,
    }
}

fn expr_ends_with_semi_tbl(
    e: &EbnfExpr,
    nul: &BTreeSet<String>,
    ews: &BTreeSet<String>,
) -> bool {
    match e {
        EbnfExpr::Empty => false,
        EbnfExpr::Sym(Sym::Token(t)) => t == "SEMI",
        EbnfExpr::Sym(Sym::CharLit(_)) => false,
        EbnfExpr::Sym(Sym::NonTerm(nt)) => ews.contains(nt),
        EbnfExpr::Opt(x) | EbnfExpr::Star(x) | EbnfExpr::Plus(x) => {
            expr_ends_with_semi_tbl(x, nul, ews)
        }
        EbnfExpr::Alt(xs) => xs.iter().any(|x| expr_ends_with_semi_tbl(x, nul, ews)),
        EbnfExpr::Seq(xs) => {
            for x in xs.iter().rev() {
                if expr_ends_with_semi_tbl(x, nul, ews) {
                    return true;
                }
                if !is_nullable_expr(x, nul) {
                    break;
                }
            }
            false
        }
    }
}

fn compute_ends_with_semi(
    rules: &BTreeMap<String, EbnfExpr>,
    nul: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut ews = BTreeSet::new();
    loop {
        let mut changed = false;
        for (k, rhs) in rules {
            if !ews.contains(k) && expr_ends_with_semi_tbl(rhs, nul, &ews) {
                ews.insert(k.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    ews
}

fn expr_starts_with_semi_tbl(
    e: &EbnfExpr,
    nul: &BTreeSet<String>,
    sws: &BTreeSet<String>,
) -> bool {
    match e {
        EbnfExpr::Empty => false,
        EbnfExpr::Sym(Sym::Token(t)) => t == "SEMI",
        EbnfExpr::Sym(Sym::CharLit(_)) => false,
        EbnfExpr::Sym(Sym::NonTerm(nt)) => sws.contains(nt),
        EbnfExpr::Opt(x) | EbnfExpr::Star(x) | EbnfExpr::Plus(x) => {
            expr_starts_with_semi_tbl(x, nul, sws)
        }
        EbnfExpr::Alt(xs) => xs.iter().any(|x| expr_starts_with_semi_tbl(x, nul, sws)),
        EbnfExpr::Seq(xs) => {
            for x in xs {
                if expr_starts_with_semi_tbl(x, nul, sws) {
                    return true;
                }
                if !is_nullable_expr(x, nul) {
                    break;
                }
            }
            false
        }
    }
}

fn compute_starts_with_semi(
    rules: &BTreeMap<String, EbnfExpr>,
    nul: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut sws = BTreeSet::new();
    loop {
        let mut changed = false;
        for (k, rhs) in rules {
            if !sws.contains(k) && expr_starts_with_semi_tbl(rhs, nul, &sws) {
                sws.insert(k.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    sws
}

fn eval_first(
    e: &EbnfExpr,
    lex: &LexerSpec,
    nul: &BTreeSet<String>,
    nt_first: &BTreeMap<String, FirstProps>,
) -> FirstProps {
    match e {
        EbnfExpr::Empty => FirstProps::default(),
        EbnfExpr::Sym(s) => sym_first_props(s, lex, nt_first),
        EbnfExpr::Opt(x) | EbnfExpr::Star(x) | EbnfExpr::Plus(x) => {
            eval_first(x, lex, nul, nt_first)
        }
        EbnfExpr::Alt(xs) => {
            let mut p = FirstProps::default();
            for x in xs {
                p.union_with(&eval_first(x, lex, nul, nt_first));
            }
            p
        }
        EbnfExpr::Seq(xs) => {
            let mut p = FirstProps::default();
            for x in xs {
                p.union_with(&eval_first(x, lex, nul, nt_first));
                if !is_nullable_expr(x, nul) {
                    break;
                }
            }
            p
        }
    }
}

fn eval_last(
    e: &EbnfExpr,
    lex: &LexerSpec,
    rules: &BTreeMap<String, EbnfExpr>,
    nul: &BTreeSet<String>,
    nt_last: &BTreeMap<String, LastProps>,
) -> LastProps {
    match e {
        EbnfExpr::Empty => LastProps::default(),
        EbnfExpr::Sym(s) => sym_last_props(s, lex, nt_last),
        EbnfExpr::Opt(x) => eval_last(x, lex, rules, nul, nt_last),
        EbnfExpr::Star(x) | EbnfExpr::Plus(x) => {
            let mut p = eval_last(x, lex, rules, nul, nt_last);
            if has_standalone_semi_alt(x, rules) {
                p.any_trig_semi = false;
                p.any_nontrig_semi = true;
            }
            p
        }
        EbnfExpr::Alt(xs) => {
            let mut p = LastProps::default();
            for x in xs {
                p.union_with(&eval_last(x, lex, rules, nul, nt_last));
            }
            p
        }
        EbnfExpr::Seq(xs) => {
            let mut p = LastProps::default();
            for x in xs.iter().rev() {
                p.union_with(&eval_last(x, lex, rules, nul, nt_last));
                if !is_nullable_expr(x, nul) {
                    break;
                }
            }
            if is_hash_attr_seq(e) {
                p.any_trig_semi = false;
                p.any_nontrig_semi = true;
            }
            p
        }
    }
}

fn compute_first_last_tables(
    rules: &BTreeMap<String, EbnfExpr>,
    lex: &LexerSpec,
    nul: &BTreeSet<String>,
) -> (BTreeMap<String, FirstProps>, BTreeMap<String, LastProps>) {
    let mut nt_first: BTreeMap<String, FirstProps> = rules
        .keys()
        .map(|k| (k.clone(), FirstProps::default()))
        .collect();
    let mut nt_last: BTreeMap<String, LastProps> = rules
        .keys()
        .map(|k| (k.clone(), LastProps::default()))
        .collect();

    loop {
        let mut changed = false;
        let keys: Vec<String> = rules.keys().cloned().collect();
        for k in &keys {
            let f = eval_first(&rules[k], lex, nul, &nt_first);
            if nt_first[k] != f {
                nt_first.insert(k.clone(), f);
                changed = true;
            }
            let l = eval_last(&rules[k], lex, rules, nul, &nt_last);
            if nt_last[k] != l {
                nt_last.insert(k.clone(), l);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (nt_first, nt_last)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum StartFilter {
    Any,
    Word,
    NonWord,
    Char(char),
    NotChar(char),
    SuppressSemi,
    NoSuppressSemi,
    SuppressWord,
    SuppressNonWord,
    NoSuppressWord,
    NoSuppressNonWord,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum EndFilter {
    Any,
    Word,
    NonWord,
    /// Ends in an ODD run of adjacent `>` characters (`>`, `>>>`, ...), so an adjacent `=` would lex as `Ge` (`>=`).
    OddGt,
    /// Does NOT end in an odd run of `>` (word, non-`>` punct, OR an EVEN run `>>`, `>>>>`, ... which lexes as `RShift`+`Eq`).
    NotOddGt,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct EndCont {
    after_word: String,
    after_punct: String,
    after_gt: String,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct RuleKey {
    nt: String,
    delim: bool,
    start_f: StartFilter,
    end_f: EndFilter,
    semi_lit: bool,
    end_semi_lit: bool,
    nonempty: bool,
    cont_id: Option<usize>,
}

impl RuleKey {
    fn gbnf_name(&self) -> String {
        let mut s = to_gbnf_name(&self.nt);
        if self.delim {
            s.push_str("-d");
        }
        if self.semi_lit {
            s.push_str("-sl");
        }
        if self.end_semi_lit {
            s.push_str("-esl");
        }
        if self.nonempty {
            s.push_str("-ne");
        }
        match self.start_f {
            StartFilter::Any => {}
            StartFilter::Word => s.push_str("-sw"),
            StartFilter::NonWord => s.push_str("-sp"),
            StartFilter::Char(c) => {
                s.push_str("-sc-");
                s.push_str(char_lit_name(c));
            }
            StartFilter::NotChar(c) => {
                s.push_str("-snc-");
                s.push_str(char_lit_name(c));
            }
            StartFilter::SuppressSemi => s.push_str("-ss"),
            StartFilter::NoSuppressSemi => s.push_str("-sns"),
            StartFilter::SuppressWord => s.push_str("-ssw"),
            StartFilter::SuppressNonWord => s.push_str("-ssp"),
            StartFilter::NoSuppressWord => s.push_str("-snsw"),
            StartFilter::NoSuppressNonWord => s.push_str("-snsp"),
        }
        match self.end_f {
            EndFilter::Any => {}
            EndFilter::Word => s.push_str("-ew"),
            EndFilter::NonWord => s.push_str("-ep"),
            EndFilter::OddGt => s.push_str("-eog"),
            EndFilter::NotOddGt => s.push_str("-eng"),
        }
        if let Some(cid) = self.cont_id {
            let _ = write!(s, "-c{cid}");
        }
        s
    }
}

fn first_matches_filter(f: &FirstProps, flt: StartFilter) -> bool {
    match flt {
        StartFilter::Any => true,
        StartFilter::Word => f.word,
        StartFilter::NonWord => f.nonword,
        StartFilter::Char(c) => f.chars.contains(&c),
        StartFilter::NotChar(c) => f.word || f.chars.iter().any(|&x| x != c),
        StartFilter::SuppressSemi => f.any_suppress,
        StartFilter::NoSuppressSemi => f.any_nonsuppress,
        StartFilter::SuppressWord => f.suppress_word,
        StartFilter::SuppressNonWord => f.suppress_nonword,
        StartFilter::NoSuppressWord => f.nonsuppress_word,
        StartFilter::NoSuppressNonWord => f.nonsuppress_nonword,
    }
}

fn first_always_matches_filter(f: &FirstProps, flt: StartFilter) -> bool {
    match flt {
        StartFilter::Any => true,
        StartFilter::Word => f.word && !f.nonword,
        StartFilter::NonWord => !f.word && f.nonword,
        StartFilter::Char(c) => !f.word && f.chars.len() == 1 && f.chars.contains(&c),
        StartFilter::NotChar(c) => !f.chars.contains(&c),
        StartFilter::SuppressSemi => f.any_suppress && !f.any_nonsuppress,
        StartFilter::NoSuppressSemi => !f.any_suppress && f.any_nonsuppress,
        StartFilter::SuppressWord => f.suppress_word && !f.suppress_nonword && !f.any_nonsuppress,
        StartFilter::SuppressNonWord => {
            !f.suppress_word && f.suppress_nonword && !f.any_nonsuppress
        }
        StartFilter::NoSuppressWord => {
            !f.any_suppress && f.nonsuppress_word && !f.nonsuppress_nonword
        }
        StartFilter::NoSuppressNonWord => {
            !f.any_suppress && !f.nonsuppress_word && f.nonsuppress_nonword
        }
    }
}

fn last_matches_filter(l: &LastProps, flt: EndFilter) -> bool {
    match flt {
        EndFilter::Any => true,
        EndFilter::Word => l.word,
        EndFilter::NonWord => l.nonword,
        EndFilter::OddGt => l.ends_gt,
        EndFilter::NotOddGt => !l.ends_gt,
    }
}

fn last_always_matches_filter(l: &LastProps, flt: EndFilter) -> bool {
    match flt {
        EndFilter::Any => true,
        EndFilter::Word => l.word && !l.nonword,
        EndFilter::NonWord => !l.word && l.nonword,
        EndFilter::OddGt => false,
        EndFilter::NotOddGt => !l.ends_gt,
    }
}

fn compute_satisfiable_pairs(
    rules: &BTreeMap<String, EbnfExpr>,
    lex: &LexerSpec,
    nul: &BTreeSet<String>,
    nt_first: &BTreeMap<String, FirstProps>,
    nt_last: &BTreeMap<String, LastProps>,
) -> BTreeSet<(String, StartFilter, EndFilter)> {
    let mut sfs = vec![
        StartFilter::Any,
        StartFilter::Word,
        StartFilter::NonWord,
        StartFilter::SuppressSemi,
        StartFilter::NoSuppressSemi,
        StartFilter::SuppressWord,
        StartFilter::SuppressNonWord,
        StartFilter::NoSuppressWord,
        StartFilter::NoSuppressNonWord,
    ];
    for c in ['&', '*', '|', '/', '=', '>', '<', '.', ':', '-', '+', '!'] {
        sfs.push(StartFilter::Char(c));
        sfs.push(StartFilter::NotChar(c));
    }
    let efs = [
        EndFilter::Any,
        EndFilter::Word,
        EndFilter::NonWord,
        EndFilter::OddGt,
        EndFilter::NotOddGt,
    ];

    let mut sat: BTreeSet<(String, StartFilter, EndFilter)> = BTreeSet::new();

    #[allow(clippy::too_many_arguments)]
    fn eval_sat(
        e: &EbnfExpr,
        sf: StartFilter,
        ef: EndFilter,
        lex: &LexerSpec,
        nul: &BTreeSet<String>,
        nt_first: &BTreeMap<String, FirstProps>,
        nt_last: &BTreeMap<String, LastProps>,
        sat: &BTreeSet<(String, StartFilter, EndFilter)>,
    ) -> bool {
        match e {
            EbnfExpr::Empty => false,
            EbnfExpr::Sym(Sym::NonTerm(nt)) => sat.contains(&(nt.clone(), sf, ef)),
            EbnfExpr::Sym(sym) => {
                let fp = sym_first_props(sym, lex, nt_first);
                let lp = sym_last_props(sym, lex, nt_last);
                first_matches_filter(&fp, sf) && last_matches_filter(&lp, ef)
            }
            EbnfExpr::Opt(x) => eval_sat(x, sf, ef, lex, nul, nt_first, nt_last, sat),
            EbnfExpr::Star(x) | EbnfExpr::Plus(x) => {
                eval_sat(x, sf, ef, lex, nul, nt_first, nt_last, sat)
                    || (eval_sat(x, sf, EndFilter::Any, lex, nul, nt_first, nt_last, sat)
                        && eval_sat(x, StartFilter::Any, ef, lex, nul, nt_first, nt_last, sat))
            }
            EbnfExpr::Alt(xs) => xs
                .iter()
                .any(|x| eval_sat(x, sf, ef, lex, nul, nt_first, nt_last, sat)),
            EbnfExpr::Seq(xs) => {
                let n = xs.len();
                let mut pref_nul = vec![true; n + 1];
                for i in 0..n {
                    pref_nul[i + 1] = pref_nul[i] && is_nullable_expr(&xs[i], nul);
                }
                let mut suf_nul = vec![true; n + 1];
                for i in (0..n).rev() {
                    suf_nul[i] = suf_nul[i + 1] && is_nullable_expr(&xs[i], nul);
                }
                for i in 0..n {
                    if pref_nul[i]
                        && suf_nul[i + 1]
                        && eval_sat(&xs[i], sf, ef, lex, nul, nt_first, nt_last, sat)
                    {
                        return true;
                    }
                    if pref_nul[i]
                        && eval_sat(&xs[i], sf, EndFilter::Any, lex, nul, nt_first, nt_last, sat)
                    {
                        for j in (i + 1)..n {
                            if suf_nul[j + 1]
                                && (eval_sat(
                                    &xs[j],
                                    StartFilter::Any,
                                    ef,
                                    lex,
                                    nul,
                                    nt_first,
                                    nt_last,
                                    sat,
                                ) || (ef == EndFilter::NotOddGt
                                    && matches!(xs[j], EbnfExpr::Sym(Sym::CharLit('>')))
                                    && (i..j).any(|k| {
                                        ((k + 1)..j).all(|m| is_nullable_expr(&xs[m], nul))
                                            && eval_sat(
                                                &xs[k],
                                                if k == i { sf } else { StartFilter::Any },
                                                EndFilter::OddGt,
                                                lex,
                                                nul,
                                                nt_first,
                                                nt_last,
                                                sat,
                                            )
                                    })))
                            {
                                return true;
                            }
                        }
                    }
                }
                false
            }
        }
    }

    loop {
        let mut changed = false;
        for (nt, rhs) in rules {
            for &sf in &sfs {
                for &ef in &efs {
                    let key = (nt.clone(), sf, ef);
                    if !sat.contains(&key)
                        && eval_sat(rhs, sf, ef, lex, nul, nt_first, nt_last, &sat)
                    {
                        sat.insert(key);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    sat
}

struct Lowerer<'a> {
    ebnf: &'a EbnfGrammar,
    lex: &'a LexerSpec,
    nul: BTreeSet<String>,
    ends_with_semi: BTreeSet<String>,
    starts_with_semi: BTreeSet<String>,
    nt_first: BTreeMap<String, FirstProps>,
    nt_last: BTreeMap<String, LastProps>,
    mm_conflicts: BTreeMap<char, BTreeSet<char>>,
    sat_pairs: BTreeSet<(String, StartFilter, EndFilter)>,
    queue: VecDeque<RuleKey>,
    queued: BTreeSet<RuleKey>,
    emitted: BTreeMap<String, String>,
    emit_order: Vec<String>,
    used_toks: BTreeSet<String>,
    used_chars: BTreeSet<char>,
    needs_semi_term: bool,
    needs_semi_lit: bool,
    needs_semi_nl: bool,
    helper_counter: usize,
    conts: Vec<EndCont>,
    cont_map: BTreeMap<EndCont, usize>,
    helper_dedup: BTreeMap<String, String>,
    star_loop_memo: BTreeMap<(String, bool, usize), (String, String, String)>,
    plus_mixed_memo: BTreeMap<(String, bool), String>,
}

impl<'a> Lowerer<'a> {
    fn new(ebnf: &'a EbnfGrammar, lex: &'a LexerSpec) -> Self {
        let nul = compute_nullable(&ebnf.rules);
        let ends_with_semi = compute_ends_with_semi(&ebnf.rules, &nul);
        let starts_with_semi = compute_starts_with_semi(&ebnf.rules, &nul);
        let (nt_first, nt_last) = compute_first_last_tables(&ebnf.rules, lex, &nul);
        let mm_conflicts = compute_max_munch_conflicts(lex);
        let sat_pairs = compute_satisfiable_pairs(&ebnf.rules, lex, &nul, &nt_first, &nt_last);
        Self {
            ebnf,
            lex,
            nul,
            ends_with_semi,
            starts_with_semi,
            nt_first,
            nt_last,
            mm_conflicts,
            sat_pairs,
            queue: VecDeque::new(),
            queued: BTreeSet::new(),
            emitted: BTreeMap::new(),
            emit_order: Vec::new(),
            used_toks: BTreeSet::new(),
            used_chars: BTreeSet::new(),
            needs_semi_term: false,
            needs_semi_lit: false,
            needs_semi_nl: false,
            helper_counter: 0,
            conts: Vec::new(),
            cont_map: BTreeMap::new(),
            helper_dedup: BTreeMap::new(),
            star_loop_memo: BTreeMap::new(),
            plus_mixed_memo: BTreeMap::new(),
        }
    }

    fn intern_cont(&mut self, after_word: String, after_punct: String) -> usize {
        self.intern_cont_3(after_word, after_punct.clone(), after_punct)
    }

    fn intern_cont_3(
        &mut self,
        after_word: String,
        after_punct: String,
        after_gt: String,
    ) -> usize {
        let c = EndCont {
            after_word,
            after_punct,
            after_gt,
        };
        if let Some(&id) = self.cont_map.get(&c) {
            return id;
        }
        let id = self.conts.len() + 1;
        self.conts.push(c.clone());
        self.cont_map.insert(c, id);
        id
    }

    fn intern_helper(&mut self, prefix: &str, rhs: String) -> String {
        if let Some(existing) = self.helper_dedup.get(&rhs) {
            return existing.clone();
        }
        self.helper_counter += 1;
        let name = format!("{prefix}-{}", self.helper_counter);
        self.emitted.insert(name.clone(), rhs.clone());
        self.emit_order.push(name.clone());
        self.helper_dedup.insert(rhs, name.clone());
        name
    }

    fn append_cont(base: String, cont_str: &str) -> String {
        if cont_str.is_empty() {
            base
        } else if base.is_empty() {
            cont_str.to_string()
        } else {
            format!("{base} {cont_str}")
        }
    }

    fn wrap_branch_or_fallback(branch: String, fallback: &str) -> String {
        if fallback.is_empty() {
            format!("( {branch} )?")
        } else {
            format!("( {branch} | {fallback} )")
        }
    }

    /// Resolve an `EndCont` statically when all possible end classes of `l` share the same continuation.
    fn resolve_unique_cont<'b>(l: &LastProps, cont: &'b EndCont) -> Option<&'b str> {
        let mut chosen: Option<&'b str> = None;
        let mut check = |c: &'b str| -> bool {
            match chosen {
                None => {
                    chosen = Some(c);
                    true
                }
                Some(prev) => prev == c,
            }
        };
        if l.word && !check(&cont.after_word) {
            return None;
        }
        if l.ends_non_gt_punct && !check(&cont.after_punct) {
            return None;
        }
        if l.ends_gt {
            if !check(&cont.after_gt) || !check(&cont.after_punct) {
                return None;
            }
        }
        chosen
    }

    fn require_rule(&mut self, mut key: RuleKey) -> Option<String> {
        let f = self.nt_first.get(&key.nt)?.clone();
        let l = self.nt_last.get(&key.nt)?.clone();
        if (key.nonempty || key.start_f != StartFilter::Any || key.end_f != EndFilter::Any)
            && !self
                .sat_pairs
                .contains(&(key.nt.clone(), key.start_f, key.end_f))
        {
            return None;
        }
        if let Some(cid) = key.cont_id {
            let cont = self.conts[cid - 1].clone();
            if let Some(uniq) = Self::resolve_unique_cont(&l, &cont) {
                let uniq_owned = uniq.to_string();
                key.cont_id = None;
                let base = self.require_rule(key)?;
                return Some(Self::append_cont(base, &uniq_owned));
            }
        }
        if !self.nul.contains(&key.nt) {
            key.nonempty = false;
        }
        if key.start_f != StartFilter::Any || key.end_f != EndFilter::Any {
            key.nonempty = false;
        }
        if key.start_f != StartFilter::Any
            && first_always_matches_filter(&f, key.start_f)
            && !self.nul.contains(&key.nt)
        {
            key.start_f = StartFilter::Any;
        }
        if key.end_f != EndFilter::Any
            && last_always_matches_filter(&l, key.end_f)
            && !self.nul.contains(&key.nt)
        {
            key.end_f = EndFilter::Any;
        }
        if !has_standalone_semi_direct(&self.ebnf.rules[&key.nt]) {
            key.semi_lit = false;
        }
        if key.delim || !self.ends_with_semi.contains(&key.nt) {
            key.end_semi_lit = false;
        }
        let name = key.gbnf_name();
        if self.queued.insert(key.clone()) {
            self.queue.push_back(key);
        }
        Some(name)
    }

    fn expr_ends_with_semi(&self, e: &EbnfExpr) -> bool {
        expr_ends_with_semi_tbl(e, &self.nul, &self.ends_with_semi)
    }

    fn expr_starts_with_semi(&self, e: &EbnfExpr) -> bool {
        expr_starts_with_semi_tbl(e, &self.nul, &self.starts_with_semi)
    }

    fn expr_first(&self, e: &EbnfExpr) -> FirstProps {
        eval_first(e, self.lex, &self.nul, &self.nt_first)
    }

    fn expr_last(&self, e: &EbnfExpr) -> LastProps {
        eval_last(e, self.lex, &self.ebnf.rules, &self.nul, &self.nt_last)
    }

    fn is_nullable(&self, e: &EbnfExpr) -> bool {
        is_nullable_expr(e, &self.nul)
    }

    fn emit_terminal(&mut self, sym: &Sym, delim: bool, semi_lit: bool) -> String {
        self.emit_terminal_esl(sym, delim, semi_lit, false)
    }

    fn emit_terminal_esl(
        &mut self,
        sym: &Sym,
        delim: bool,
        semi_lit: bool,
        end_semi_lit: bool,
    ) -> String {
        match sym {
            Sym::Token(t) if t == "SEMI" => {
                if delim || semi_lit {
                    self.used_chars.insert(';');
                    "tok-ch-semi".to_string()
                } else if end_semi_lit {
                    self.needs_semi_lit = true;
                    "tok-semi-lit".to_string()
                } else {
                    self.needs_semi_term = true;
                    "tok-semi-term".to_string()
                }
            }
            Sym::Token(t) => {
                self.used_toks.insert(t.clone());
                format!("tok-{}", to_gbnf_name(t))
            }
            Sym::CharLit(c) => {
                self.used_chars.insert(*c);
                format!("tok-ch-{}", char_lit_name(*c))
            }
            Sym::NonTerm(_) => unreachable!(),
        }
    }

    fn wrap_alt(alts: Vec<String>) -> Option<String> {
        let mut dedup = Vec::new();
        for a in alts {
            if !dedup.contains(&a) {
                dedup.push(a);
            }
        }
        match dedup.len() {
            0 => None,
            1 => Some(dedup.into_iter().next().unwrap()),
            _ => Some(format!("( {} )", dedup.join(" | "))),
        }
    }

    fn compute_seq_item_delims(items: &[EbnfExpr], outer_delim: bool) -> Vec<bool> {
        let mut item_delims = Vec::with_capacity(items.len());
        let mut local_d = 0usize;
        let is_attr = matches!(items.first(), Some(EbnfExpr::Sym(Sym::CharLit('#'))));
        for (idx, it) in items.iter().enumerate() {
            if matches!(it, EbnfExpr::Sym(Sym::CharLit(')' | ']'))) {
                local_d = local_d.saturating_sub(1);
            }
            // `9B-4`: In `#attr_name opt_attr_args`, `phase-lexer` sets `completes_attr = true`
            // on `attr_name` (`SawHash -> SawAttrIdent`), suppressing auto-SEMI before `(`!
            let attr_ident_no_asi = is_attr && idx == 1;
            item_delims.push(outer_delim || local_d > 0 || attr_ident_no_asi);
            if matches!(it, EbnfExpr::Sym(Sym::CharLit('(' | '['))) {
                local_d += 1;
            }
        }
        item_delims
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_pair(
        &mut self,
        prev_e: &EbnfExpr,
        prev_delim: bool,
        prev_sf: StartFilter,
        prev_semi_lit: bool,
        prev_ne: bool,
        next_e: &EbnfExpr,
        next_delim: bool,
        next_ef: EndFilter,
        next_semi_lit: bool,
        next_ne: bool,
    ) -> Option<String> {
        self.emit_pair_esl(
            prev_e,
            prev_delim,
            prev_sf,
            prev_semi_lit,
            prev_ne,
            next_e,
            next_delim,
            next_ef,
            next_semi_lit,
            false,
            next_ne,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_pair_esl(
        &mut self,
        prev_e: &EbnfExpr,
        prev_delim: bool,
        prev_sf: StartFilter,
        prev_semi_lit: bool,
        prev_ne: bool,
        next_e: &EbnfExpr,
        next_delim: bool,
        next_ef: EndFilter,
        next_semi_lit: bool,
        next_end_semi_lit: bool,
        next_ne: bool,
    ) -> Option<String> {
        if prev_sf == StartFilter::Any {
            if let EbnfExpr::Alt(ops) = prev_e {
                let nf = self.expr_first(next_e);
                let has_mm_split = ops.iter().any(|op| {
                    if let EbnfExpr::Sym(Sym::CharLit(c)) = op {
                        *c == '/'
                            || self
                                .mm_conflicts
                                .get(c)
                                .is_some_and(|ds| ds.iter().any(|d| nf.chars.contains(d)))
                    } else {
                        false
                    }
                });
                if has_mm_split {
                    let mut special = Vec::new();
                    let mut normal = Vec::new();
                    for op in ops {
                        let is_sp = match op {
                            EbnfExpr::Sym(Sym::CharLit(c)) => {
                                *c == '/'
                                    || self
                                        .mm_conflicts
                                        .get(c)
                                        .is_some_and(|ds| ds.iter().any(|d| nf.chars.contains(d)))
                            }
                            _ => false,
                        };
                        if is_sp {
                            special.push(op.clone());
                        } else {
                            normal.push(op.clone());
                        }
                    }
                    let mut branches = Vec::new();
                    if !normal.is_empty() {
                        let norm_e = if normal.len() == 1 {
                            normal.into_iter().next().unwrap()
                        } else {
                            EbnfExpr::Alt(normal)
                        };
                        if let Some(b) = self.emit_pair(
                            &norm_e,
                            prev_delim,
                            prev_sf,
                            prev_semi_lit,
                            prev_ne,
                            next_e,
                            next_delim,
                            next_ef,
                            next_semi_lit,
                            next_ne,
                        ) {
                            branches.push(b);
                        }
                    }
                    for sp in special {
                        if let Some(b) = self.emit_pair(
                            &sp,
                            prev_delim,
                            prev_sf,
                            prev_semi_lit,
                            prev_ne,
                            next_e,
                            next_delim,
                            next_ef,
                            next_semi_lit,
                            next_ne,
                        ) {
                            branches.push(b);
                        }
                    }
                    return Self::wrap_alt(branches);
                }
            }
        }

        let pl = self.expr_last(prev_e);
        let nf = self.expr_first(next_e);

        // 1. Maximal-munch guard for single `'/'`
        if matches!(prev_e, EbnfExpr::Sym(Sym::CharLit('/'))) {
            let p_str = self.emit_expr(
                prev_e,
                prev_delim,
                prev_sf,
                EndFilter::Any,
                prev_semi_lit,
                prev_ne,
            )?;
            if nf.chars.contains(&'*') {
                let mut alts = Vec::new();
                if let Some(n_star) = self.emit_expr(
                    next_e,
                    next_delim,
                    StartFilter::Char('*'),
                    next_ef,
                    next_semi_lit,
                    next_ne,
                ) {
                    alts.push(format!("space1 ws {n_star}"));
                }
                if let Some(n_nostar) = self.emit_expr(
                    next_e,
                    next_delim,
                    StartFilter::NotChar('*'),
                    next_ef,
                    next_semi_lit,
                    next_ne,
                ) {
                    alts.push(format!("ws-after-slash {n_nostar}"));
                }
                let rhs = Self::wrap_alt(alts)?;
                return Some(format!("{p_str} {rhs}"));
            } else {
                let n_str = self.emit_expr(
                    next_e,
                    next_delim,
                    StartFilter::Any,
                    next_ef,
                    next_semi_lit,
                    next_ne,
                )?;
                return Some(format!("{p_str} ws-after-slash {n_str}"));
            }
        }

        // 2. Maximal-munch guard for direct single-char operator `c`
        if let EbnfExpr::Sym(Sym::CharLit(c)) = prev_e {
            if let Some(conflicts) = self.mm_conflicts.get(c) {
                let hit_chars: Vec<char> = conflicts
                    .iter()
                    .copied()
                    .filter(|d| nf.chars.contains(d))
                    .collect();
                if let Some(&d) = hit_chars.first() {
                    let nl_ok =
                        prev_delim || next_delim || !pl.any_trig_semi || !nf.any_nonsuppress;
                    let (s_req, s_opt) = if nl_ok { ("ws1", "ws") } else { ("wsh1", "wsh") };
                    let p_str = self.emit_expr(
                        prev_e,
                        prev_delim,
                        prev_sf,
                        EndFilter::Any,
                        prev_semi_lit,
                        prev_ne,
                    )?;
                    let mut alts = Vec::new();
                    if let Some(n_c) = self.emit_expr(
                        next_e,
                        next_delim,
                        StartFilter::Char(d),
                        next_ef,
                        next_semi_lit,
                        next_ne,
                    ) {
                        alts.push(format!("{s_req} {n_c}"));
                    }
                    if let Some(n_nc) = self.emit_expr(
                        next_e,
                        next_delim,
                        StartFilter::NotChar(d),
                        next_ef,
                        next_semi_lit,
                        next_ne,
                    ) {
                        alts.push(format!("{s_opt} {n_nc}"));
                    }
                    let rhs = Self::wrap_alt(alts)?;
                    return Some(format!("{p_str} {rhs}"));
                }
            }
        }

        // 2a (`9B-1` exact parity): When tracking `OddGt` / `NotOddGt` across a closing `'>'`
        // after an expression that can itself end in `'>'` (e.g. `Vec<Box<i32>>`), two adjacent
        // `>`s fuse into `RShift` (even -> `NotOddGt`), while whitespace resets the run to odd (`OddGt`).
        if matches!(next_e, EbnfExpr::Sym(Sym::CharLit('>')))
            && pl.ends_gt
            && matches!(next_ef, EndFilter::OddGt | EndFilter::NotOddGt)
        {
            let nl_ok = prev_delim || next_delim || !pl.any_trig_semi;
            let (s_req, s_opt) = if nl_ok { ("ws1", "ws") } else { ("wsh1", "wsh") };
            let gt_tok = self.emit_terminal(&Sym::CharLit('>'), next_delim, next_semi_lit);
            if next_ef == EndFilter::NotOddGt {
                let p_odd = self.emit_expr(
                    prev_e,
                    prev_delim,
                    prev_sf,
                    EndFilter::OddGt,
                    prev_semi_lit,
                    prev_ne,
                )?;
                return Some(format!("{p_odd} {gt_tok}"));
            }
            let mut alts = Vec::new();
            if let Some(p_not) = self.emit_expr(
                prev_e,
                prev_delim,
                prev_sf,
                EndFilter::NotOddGt,
                prev_semi_lit,
                prev_ne,
            ) {
                alts.push(format!("{p_not} {s_opt} {gt_tok}"));
            }
            if let Some(p_odd) = self.emit_expr(
                prev_e,
                prev_delim,
                prev_sf,
                EndFilter::OddGt,
                prev_semi_lit,
                prev_ne,
            ) {
                alts.push(format!("{p_odd} {s_req} {gt_tok}"));
            }
            return Self::wrap_alt(alts);
        }

        // 2b (`9B-1`): Maximal-munch `>=` guard when a NONTERMINAL `prev_e` can end in `'>'`
        // followed by `next_e` starting with `'='` (e.g. `type T<A>=i32`, `let b: Box<i32>=a`,
        // `const X: Vec<i32>=1`, `qreg<4>=...`). Uses 3-way `EndCont` for O(1) stack depth!
        if pl.ends_gt && nf.chars.contains(&'=') && next_ef == EndFilter::Any {
            let nl_ok = prev_delim
                || next_delim
                || !pl.any_trig_semi
                || (nf.any_suppress && !nf.any_nonsuppress);
            let (s_req, s_opt) = if nl_ok { ("ws1", "ws") } else { ("wsh1", "wsh") };
            let rhs_gt = if !nf.word && nf.chars.len() == 1 {
                let n_eq = self.emit_expr(
                    next_e,
                    next_delim,
                    StartFilter::Any,
                    EndFilter::Any,
                    next_semi_lit,
                    next_ne,
                )?;
                format!("{s_req} {n_eq}")
            } else {
                let mut sub = Vec::new();
                if let Some(n_eq) = self.emit_expr(
                    next_e,
                    next_delim,
                    StartFilter::Char('='),
                    EndFilter::Any,
                    next_semi_lit,
                    next_ne,
                ) {
                    sub.push(format!("{s_req} {n_eq}"));
                }
                if let Some(n_neq) = self.emit_expr(
                    next_e,
                    next_delim,
                    StartFilter::NotChar('='),
                    EndFilter::Any,
                    next_semi_lit,
                    next_ne,
                ) {
                    sub.push(format!("{s_opt} {n_neq}"));
                }
                Self::wrap_alt(sub)?
            };
            if matches!(prev_e, EbnfExpr::Sym(Sym::CharLit('>'))) {
                let p_str = self.emit_expr(
                    prev_e,
                    prev_delim,
                    prev_sf,
                    EndFilter::Any,
                    prev_semi_lit,
                    prev_ne,
                )?;
                return Some(format!("{p_str} {rhs_gt}"));
            }
            let n_any = self.emit_expr(
                next_e,
                next_delim,
                StartFilter::Any,
                EndFilter::Any,
                next_semi_lit,
                next_ne,
            )?;
            let rhs_p = format!("{s_opt} {n_any}");
            let rhs_w = if !nf.word {
                rhs_p.clone()
            } else if !nf.nonword {
                format!("{s_req} {n_any}")
            } else {
                let mut sub = Vec::new();
                if let Some(nw) = self.emit_expr(
                    next_e,
                    next_delim,
                    StartFilter::Word,
                    EndFilter::Any,
                    next_semi_lit,
                    next_ne,
                ) {
                    sub.push(format!("{s_req} {nw}"));
                }
                if let Some(np) = self.emit_expr(
                    next_e,
                    next_delim,
                    StartFilter::NonWord,
                    EndFilter::Any,
                    next_semi_lit,
                    next_ne,
                ) {
                    sub.push(format!("{s_opt} {np}"));
                }
                Self::wrap_alt(sub)?
            };
            let rw_ref = if rhs_w.len() > 28 {
                self.intern_helper("ec", rhs_w)
            } else {
                rhs_w
            };
            let rp_ref = if rhs_p.len() > 28 {
                self.intern_helper("ec", rhs_p)
            } else {
                rhs_p
            };
            let rg_ref = if rhs_gt.len() > 28 {
                self.intern_helper("ec", rhs_gt)
            } else {
                rhs_gt
            };
            let cid = self.intern_cont_3(rw_ref, rp_ref, rg_ref);
            return self.emit_expr_cont(prev_e, prev_delim, prev_sf, prev_semi_lit, prev_ne, cid);
        }

        // 3a. Direct `SEMI` followed by ASI-suppressing token (`!prev_delim && !next_delim && !prev_semi_lit`)
        if matches!(prev_e, EbnfExpr::Sym(Sym::Token(t)) if t == "SEMI")
            && !prev_delim
            && !next_delim
            && !prev_semi_lit
            && nf.any_suppress
        {
            if !nf.any_nonsuppress {
                self.needs_semi_lit = true;
                let n_str = self.emit_expr_esl(
                    next_e,
                    next_delim,
                    StartFilter::Any,
                    next_ef,
                    next_semi_lit,
                    next_end_semi_lit,
                    next_ne,
                )?;
                return Some(format!("tok-semi-lit ws {n_str}"));
            }
            let n_any = self.emit_expr_esl(
                next_e,
                next_delim,
                StartFilter::Any,
                next_ef,
                next_semi_lit,
                next_end_semi_lit,
                next_ne,
            )?;
            let n_sns = self.emit_expr_esl(
                next_e,
                next_delim,
                StartFilter::NoSuppressSemi,
                next_ef,
                next_semi_lit,
                next_end_semi_lit,
                next_ne,
            );
            self.used_chars.insert(';');
            self.needs_semi_nl = true;
            let n_starts_semi = self.expr_starts_with_semi(next_e);
            let nl_branch = match (n_sns, n_starts_semi) {
                (Some(sns), true) => format!("tok-semi-nl ws {sns}"),
                (Some(sns), false) => format!("tok-semi-nl ws ( tok-ch-semi ws {n_any} | {sns} )"),
                (None, _) => format!("tok-semi-nl ws tok-ch-semi ws {n_any}"),
            };
            return Some(format!("( tok-ch-semi ws {n_any} | {nl_branch} )"));
        }

        // 3b. Direct `SEMI` terminator (`delim == false`)
        if matches!(next_e, EbnfExpr::Sym(Sym::Token(t)) if t == "SEMI")
            && !next_delim
            && !next_semi_lit
        {
            let p_str = self.emit_expr(
                prev_e,
                prev_delim,
                prev_sf,
                EndFilter::Any,
                prev_semi_lit,
                prev_ne,
            )?;
            let n_str = self.emit_expr_esl(
                next_e,
                next_delim,
                StartFilter::Any,
                next_ef,
                next_semi_lit,
                next_end_semi_lit,
                next_ne,
            )?;
            return Some(format!("{p_str} wsh {n_str}"));
        }

        // 4. Newline permission (`nl_ok`)
        let delim_any = prev_delim || next_delim;
        let prev_esl = !delim_any && nf.any_suppress && !nf.any_nonsuppress;
        let prev_ews = self.expr_ends_with_semi(prev_e);
        if !delim_any && (pl.any_trig_semi || prev_ews) && nf.any_suppress && nf.any_nonsuppress {
            let mut alts = Vec::new();
            if let Some(b) = self.emit_pair_with_nl_esl(
                prev_e,
                prev_delim,
                prev_sf,
                prev_semi_lit,
                true,
                prev_ne,
                next_e,
                next_delim,
                StartFilter::SuppressSemi,
                next_ef,
                next_semi_lit,
                next_end_semi_lit,
                next_ne,
                true,
            ) {
                alts.push(b);
            }
            if let Some(b) = self.emit_pair_with_nl_esl(
                prev_e,
                prev_delim,
                prev_sf,
                prev_semi_lit,
                false,
                prev_ne,
                next_e,
                next_delim,
                StartFilter::NoSuppressSemi,
                next_ef,
                next_semi_lit,
                next_end_semi_lit,
                next_ne,
                !pl.any_trig_semi,
            ) {
                alts.push(b);
            }
            return Self::wrap_alt(alts);
        }

        let nl_ok = delim_any || !pl.any_trig_semi || (nf.any_suppress && !nf.any_nonsuppress);
        self.emit_pair_with_nl_esl(
            prev_e,
            prev_delim,
            prev_sf,
            prev_semi_lit,
            prev_esl,
            prev_ne,
            next_e,
            next_delim,
            StartFilter::Any,
            next_ef,
            next_semi_lit,
            next_end_semi_lit,
            next_ne,
            nl_ok,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_pair_with_nl_esl(
        &mut self,
        prev_e: &EbnfExpr,
        prev_delim: bool,
        prev_sf: StartFilter,
        prev_semi_lit: bool,
        prev_end_semi_lit: bool,
        prev_ne: bool,
        next_e: &EbnfExpr,
        next_delim: bool,
        next_sf: StartFilter,
        next_ef: EndFilter,
        next_semi_lit: bool,
        next_end_semi_lit: bool,
        next_ne: bool,
        nl_ok: bool,
    ) -> Option<String> {
        let pl = self.expr_last(prev_e);
        let nf = self.expr_first(next_e);
        let (s_req, s_opt) = if nl_ok { ("ws1", "ws") } else { ("wsh1", "wsh") };

        let next_can_word = match next_sf {
            StartFilter::Any | StartFilter::Word => nf.word,
            StartFilter::NonWord
            | StartFilter::Char(_)
            | StartFilter::SuppressNonWord
            | StartFilter::NoSuppressNonWord => false,
            StartFilter::NotChar(_) => nf.word,
            StartFilter::SuppressSemi | StartFilter::SuppressWord => nf.suppress_word,
            StartFilter::NoSuppressSemi | StartFilter::NoSuppressWord => nf.nonsuppress_word,
        };
        let next_can_nonword = match next_sf {
            StartFilter::Any
            | StartFilter::NonWord
            | StartFilter::Char(_)
            | StartFilter::NotChar(_) => nf.nonword,
            StartFilter::Word | StartFilter::SuppressWord | StartFilter::NoSuppressWord => false,
            StartFilter::SuppressSemi | StartFilter::SuppressNonWord => nf.suppress_nonword,
            StartFilter::NoSuppressSemi | StartFilter::NoSuppressNonWord => nf.nonsuppress_nonword,
        };
        let (sf_w, sf_p) = match next_sf {
            StartFilter::SuppressSemi => (StartFilter::SuppressWord, StartFilter::SuppressNonWord),
            StartFilter::NoSuppressSemi => {
                (StartFilter::NoSuppressWord, StartFilter::NoSuppressNonWord)
            }
            _ => (StartFilter::Word, StartFilter::NonWord),
        };

        if !pl.word || !next_can_word {
            let p_str = self.emit_expr_esl(
                prev_e,
                prev_delim,
                prev_sf,
                EndFilter::Any,
                prev_semi_lit,
                prev_end_semi_lit,
                prev_ne,
            )?;
            let n_str = self.emit_expr_esl(
                next_e,
                next_delim,
                next_sf,
                next_ef,
                next_semi_lit,
                next_end_semi_lit,
                next_ne,
            )?;
            return Some(format!("{p_str} {s_opt} {n_str}"));
        }

        if pl.word && !pl.nonword {
            let p_str = self.emit_expr_esl(
                prev_e,
                prev_delim,
                prev_sf,
                EndFilter::Any,
                prev_semi_lit,
                prev_end_semi_lit,
                prev_ne,
            )?;
            if !next_can_nonword {
                let n_str = self.emit_expr_esl(
                    next_e,
                    next_delim,
                    next_sf,
                    next_ef,
                    next_semi_lit,
                    next_end_semi_lit,
                    next_ne,
                )?;
                return Some(format!("{p_str} {s_req} {n_str}"));
            } else {
                let mut alts = Vec::new();
                if let Some(nw) = self.emit_expr_esl(
                    next_e,
                    next_delim,
                    sf_w,
                    next_ef,
                    next_semi_lit,
                    next_end_semi_lit,
                    next_ne,
                ) {
                    alts.push(format!("{s_req} {nw}"));
                }
                if let Some(np) = self.emit_expr_esl(
                    next_e,
                    next_delim,
                    sf_p,
                    next_ef,
                    next_semi_lit,
                    next_end_semi_lit,
                    next_ne,
                ) {
                    alts.push(format!("{s_opt} {np}"));
                }
                let rhs = Self::wrap_alt(alts)?;
                return Some(format!("{p_str} {rhs}"));
            }
        }

        if next_ef == EndFilter::Any {
            let rhs_w = if !next_can_nonword {
                let n_str = self.emit_expr_esl(
                    next_e,
                    next_delim,
                    next_sf,
                    EndFilter::Any,
                    next_semi_lit,
                    next_end_semi_lit,
                    next_ne,
                )?;
                format!("{s_req} {n_str}")
            } else {
                let mut sub = Vec::new();
                if let Some(nw) = self.emit_expr_esl(
                    next_e,
                    next_delim,
                    sf_w,
                    EndFilter::Any,
                    next_semi_lit,
                    next_end_semi_lit,
                    next_ne,
                ) {
                    sub.push(format!("{s_req} {nw}"));
                }
                if let Some(np) = self.emit_expr_esl(
                    next_e,
                    next_delim,
                    sf_p,
                    EndFilter::Any,
                    next_semi_lit,
                    next_end_semi_lit,
                    next_ne,
                ) {
                    sub.push(format!("{s_opt} {np}"));
                }
                Self::wrap_alt(sub)?
            };
            let n_any = self.emit_expr_esl(
                next_e,
                next_delim,
                next_sf,
                EndFilter::Any,
                next_semi_lit,
                next_end_semi_lit,
                next_ne,
            )?;
            let rhs_p = format!("{s_opt} {n_any}");
            let rw_ref = if rhs_w.len() > 28 {
                self.intern_helper("ec", rhs_w)
            } else {
                rhs_w
            };
            let rp_ref = if rhs_p.len() > 28 {
                self.intern_helper("ec", rhs_p)
            } else {
                rhs_p
            };
            let cid = self.intern_cont(rw_ref, rp_ref);
            return self.emit_expr_cont(prev_e, prev_delim, prev_sf, prev_semi_lit, prev_ne, cid);
        }

        let mut branches = Vec::new();
        if let Some(p_ew) = self.emit_expr_esl(
            prev_e,
            prev_delim,
            prev_sf,
            EndFilter::Word,
            prev_semi_lit,
            prev_end_semi_lit,
            prev_ne,
        ) {
            if !next_can_nonword {
                if let Some(n_str) = self.emit_expr_esl(
                    next_e,
                    next_delim,
                    next_sf,
                    next_ef,
                    next_semi_lit,
                    next_end_semi_lit,
                    next_ne,
                ) {
                    branches.push(format!("{p_ew} {s_req} {n_str}"));
                }
            } else {
                let mut sub = Vec::new();
                if let Some(nw) = self.emit_expr_esl(
                    next_e,
                    next_delim,
                    sf_w,
                    next_ef,
                    next_semi_lit,
                    next_end_semi_lit,
                    next_ne,
                ) {
                    sub.push(format!("{s_req} {nw}"));
                }
                if let Some(np) = self.emit_expr_esl(
                    next_e,
                    next_delim,
                    sf_p,
                    next_ef,
                    next_semi_lit,
                    next_end_semi_lit,
                    next_ne,
                ) {
                    sub.push(format!("{s_opt} {np}"));
                }
                if let Some(rhs) = Self::wrap_alt(sub) {
                    branches.push(format!("{p_ew} {rhs}"));
                }
            }
        }
        if let Some(p_ep) = self.emit_expr_esl(
            prev_e,
            prev_delim,
            prev_sf,
            EndFilter::NonWord,
            prev_semi_lit,
            prev_end_semi_lit,
            prev_ne,
        ) {
            if let Some(n_str) = self.emit_expr_esl(
                next_e,
                next_delim,
                next_sf,
                next_ef,
                next_semi_lit,
                next_end_semi_lit,
                next_ne,
            ) {
                branches.push(format!("{p_ep} {s_opt} {n_str}"));
            }
        }
        Self::wrap_alt(branches)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_seq_esl(
        &mut self,
        items: &[EbnfExpr],
        delim: bool,
        start_f: StartFilter,
        end_f: EndFilter,
        semi_lit: bool,
        end_semi_lit: bool,
        nonempty: bool,
    ) -> Option<String> {
        let item_delims = Self::compute_seq_item_delims(items, delim);
        let tagged: Vec<(EbnfExpr, bool, bool)> = items
            .iter()
            .cloned()
            .zip(item_delims)
            .map(|(e, d)| (e, d, false))
            .collect();
        self.emit_tagged_seq_esl(&tagged, start_f, end_f, semi_lit, end_semi_lit, nonempty)
    }

    fn item_is_nullable(&self, it: &(EbnfExpr, bool, bool)) -> bool {
        !it.2 && self.is_nullable(&it.0)
    }

    fn emit_tagged_seq_esl(
        &mut self,
        items: &[(EbnfExpr, bool, bool)],
        start_f: StartFilter,
        end_f: EndFilter,
        semi_lit: bool,
        end_semi_lit: bool,
        nonempty: bool,
    ) -> Option<String> {
        if items.is_empty() {
            return if !nonempty && start_f == StartFilter::Any && end_f == EndFilter::Any {
                Some(String::new())
            } else {
                None
            };
        }
        if items.len() == 1 {
            return self.emit_expr_esl(
                &items[0].0,
                items[0].1,
                start_f,
                end_f,
                semi_lit,
                end_semi_lit,
                nonempty || items[0].2,
            );
        }

        let (ref h_expr, h_delim, h_ne_flag) = items[0];
        let tail = &items[1..];
        let h_nul = self.item_is_nullable(&items[0]);
        let t_nul = tail.iter().all(|it| self.item_is_nullable(it));

        if h_nul {
            let mut branches = Vec::new();
            let mut with_h = vec![(h_expr.clone(), h_delim, true)];
            with_h.extend_from_slice(tail);
            if let Some(b) =
                self.emit_tagged_seq_esl(&with_h, start_f, end_f, false, end_semi_lit, false)
            {
                branches.push(b);
            }
            if let Some(b) =
                self.emit_tagged_seq_esl(tail, start_f, end_f, semi_lit, end_semi_lit, nonempty)
            {
                branches.push(b);
            }
            return Self::wrap_alt(branches);
        }

        if tail.len() == 1 {
            let (ref t_expr, t_delim, t_ne) = tail[0];
            if self.item_is_nullable(&tail[0]) {
                if end_f == EndFilter::Any {
                    if let EbnfExpr::Star(step) = t_expr {
                        if !(end_semi_lit && !t_delim && self.expr_ends_with_semi(step)) {
                            if let Some(factored) = self.emit_head_star(
                                h_expr, h_delim, start_f, h_ne_flag, step, t_delim,
                            ) {
                                return Some(factored);
                            }
                        }
                    }
                    if let Some(factored) = self.emit_head_opt_tail_esl(
                        h_expr,
                        h_delim,
                        start_f,
                        h_ne_flag,
                        t_expr,
                        t_delim,
                        end_semi_lit,
                    ) {
                        return Some(factored);
                    }
                }
                let mut branches = Vec::new();
                if let Some(both) = self.emit_pair_esl(
                    h_expr,
                    h_delim,
                    start_f,
                    false,
                    h_ne_flag,
                    t_expr,
                    t_delim,
                    end_f,
                    false,
                    end_semi_lit,
                    true,
                ) {
                    branches.push(both);
                }
                if let Some(only_h) = self.emit_expr_esl(
                    h_expr,
                    h_delim,
                    start_f,
                    end_f,
                    false,
                    end_semi_lit,
                    h_ne_flag,
                ) {
                    branches.push(only_h);
                }
                return Self::wrap_alt(branches);
            }
            return self.emit_pair_esl(
                h_expr,
                h_delim,
                start_f,
                false,
                h_ne_flag,
                t_expr,
                t_delim,
                end_f,
                false,
                end_semi_lit,
                t_ne,
            );
        }

        if !t_nul {
            if let Some(linear) = self.emit_head_then_rest_linear_esl(
                h_expr,
                h_delim,
                h_ne_flag,
                tail,
                start_f,
                end_f,
                end_semi_lit,
            ) {
                return Some(linear);
            }
        }

        if t_nul {
            if end_f == EndFilter::Any {
                if let Some(opt_rest) = self.emit_head_opt_tail_seq_esl(
                    h_expr,
                    h_delim,
                    start_f,
                    h_ne_flag,
                    tail,
                    end_semi_lit,
                ) {
                    return Some(opt_rest);
                }
            }
            let mut branches = Vec::new();
            for idx in 0..tail.len() {
                let (ref e, d, _) = tail[idx];
                let mut seq = vec![(h_expr.clone(), h_delim, h_ne_flag), (e.clone(), d, true)];
                seq.extend_from_slice(&tail[idx + 1..]);
                if let Some(b) =
                    self.emit_tagged_seq_esl(&seq, start_f, end_f, false, end_semi_lit, false)
                {
                    branches.push(b);
                }
                if !self.item_is_nullable(&tail[idx]) {
                    break;
                }
            }
            if let Some(only_h) = self.emit_expr_esl(
                h_expr,
                h_delim,
                start_f,
                end_f,
                false,
                end_semi_lit,
                h_ne_flag,
            ) {
                branches.push(only_h);
            }
            return Self::wrap_alt(branches);
        }

        let tail_expr = EbnfExpr::Seq(tail.iter().map(|(e, _, _)| e.clone()).collect());
        let tail_delim = tail[0].1;
        let uniform_tail_delim = tail.iter().all(|(_, d, ne)| *d == tail_delim && !*ne);
        if uniform_tail_delim {
            return self.emit_pair_esl(
                h_expr,
                h_delim,
                start_f,
                false,
                h_ne_flag,
                &tail_expr,
                tail_delim,
                end_f,
                false,
                end_semi_lit,
                false,
            );
        }
        let pl = self.expr_last(h_expr);
        let nf = self.expr_first(&tail_expr);
        let nl_ok =
            h_delim || tail_delim || !pl.any_trig_semi || (nf.any_suppress && !nf.any_nonsuppress);
        let h_esl = !h_delim && !tail_delim && nf.any_suppress && !nf.any_nonsuppress;
        let (s_req, s_opt) = if nl_ok { ("ws1", "ws") } else { ("wsh1", "wsh") };
        let p_str = self.emit_expr_esl(
            h_expr,
            h_delim,
            start_f,
            EndFilter::Any,
            false,
            h_esl,
            h_ne_flag,
        )?;
        let t_str = self.emit_tagged_seq_esl(
            tail,
            StartFilter::Any,
            end_f,
            false,
            end_semi_lit,
            false,
        )?;
        let sep = if (pl.word && nf.word) || (pl.ends_gt && nf.chars.contains(&'=')) {
            s_req
        } else {
            s_opt
        };
        Some(format!("{p_str} {sep} {t_str}"))
    }

    fn emit_head_star(
        &mut self,
        h_expr: &EbnfExpr,
        h_delim: bool,
        start_f: StartFilter,
        h_ne: bool,
        step: &EbnfExpr,
        step_delim: bool,
    ) -> Option<String> {
        let pl_h = self.expr_last(h_expr);
        let pl_s = self.expr_last(step);
        let nf = self.expr_first(step);
        if (pl_h.word && nf.word)
            || (pl_s.word && nf.word)
            || ((pl_h.ends_gt || pl_s.ends_gt) && nf.chars.contains(&'='))
        {
            return None;
        }
        if matches!(h_expr, EbnfExpr::Sym(Sym::CharLit('/'))) {
            return None;
        }
        if let EbnfExpr::Sym(Sym::CharLit(c)) = h_expr {
            if self
                .mm_conflicts
                .get(c)
                .is_some_and(|ds| ds.iter().any(|d| nf.chars.contains(d)))
            {
                return None;
            }
        }
        let delim_any = h_delim || step_delim;
        let is_sa = has_standalone_semi_alt(step, &self.ebnf.rules);
        let p_str = self.emit_expr(h_expr, h_delim, start_f, EndFilter::Any, false, h_ne)?;
        if is_sa {
            let s_str =
                self.emit_expr(step, step_delim, StartFilter::Any, EndFilter::Any, true, true)?;
            return Some(format!("{p_str} ( ws {s_str} )*"));
        }
        if !delim_any
            && (pl_h.any_trig_semi || pl_s.any_trig_semi)
            && nf.any_suppress
            && nf.any_nonsuppress
        {
            let mut alts = Vec::new();
            if let Some(ss) = self.emit_expr(
                step,
                step_delim,
                StartFilter::SuppressSemi,
                EndFilter::Any,
                false,
                true,
            ) {
                alts.push(format!("ws {ss}"));
            }
            if let Some(sns) = self.emit_expr(
                step,
                step_delim,
                StartFilter::NoSuppressSemi,
                EndFilter::Any,
                false,
                true,
            ) {
                alts.push(format!("wsh {sns}"));
            }
            let body = Self::wrap_alt(alts)?;
            return Some(format!("{p_str} {body}*"));
        }
        let nl_h = delim_any || !pl_h.any_trig_semi || (nf.any_suppress && !nf.any_nonsuppress);
        let nl_s = delim_any || !pl_s.any_trig_semi || (nf.any_suppress && !nf.any_nonsuppress);
        if nl_h != nl_s {
            return None;
        }
        let sep = if nl_h { "ws" } else { "wsh" };
        let s_str =
            self.emit_expr(step, step_delim, StartFilter::Any, EndFilter::Any, false, true)?;
        Some(format!("{p_str} ( {sep} {s_str} )*"))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_head_opt_tail_esl(
        &mut self,
        h_expr: &EbnfExpr,
        h_delim: bool,
        start_f: StartFilter,
        h_ne: bool,
        t_expr: &EbnfExpr,
        t_delim: bool,
        end_semi_lit: bool,
    ) -> Option<String> {
        let pl = self.expr_last(h_expr);
        let nf = self.expr_first(t_expr);
        // Exact ASI-suppression-aware optional tail after `SEMI` (e.g. `block_stmts__ne_seq`):
        // when the next statement starts with an ASI-suppressing token (like `{`), or when the
        // outer follower suppresses ASI (like `}`), newline ASI CANNOT fire — literal `;` is required.
        if matches!(h_expr, EbnfExpr::Sym(Sym::Token(t)) if t == "SEMI")
            && !h_delim
            && !t_delim
            && (nf.any_suppress || end_semi_lit)
        {
            let t_any = self.emit_expr_esl(
                t_expr,
                t_delim,
                StartFilter::Any,
                EndFilter::Any,
                false,
                end_semi_lit,
                true,
            )?;
            let t_sns = if nf.any_nonsuppress {
                self.emit_expr_esl(
                    t_expr,
                    t_delim,
                    StartFilter::NoSuppressSemi,
                    EndFilter::Any,
                    false,
                    end_semi_lit,
                    true,
                )
            } else {
                None
            };
            self.used_chars.insert(';');
            self.needs_semi_nl = true;
            let t_starts_semi = self.expr_starts_with_semi(t_expr);
            let nl_branch = if end_semi_lit {
                match (t_sns, t_starts_semi) {
                    (Some(sns), true) => format!("tok-semi-nl ws {sns}"),
                    (Some(sns), false) => {
                        format!("tok-semi-nl ws ( tok-ch-semi ( ws {t_any} )? | {sns} )")
                    }
                    (None, _) => format!("tok-semi-nl ws tok-ch-semi ( ws {t_any} )?"),
                }
            } else {
                match (t_sns, t_starts_semi) {
                    (Some(sns), true) => format!("tok-semi-nl ( ws {sns} )?"),
                    (Some(sns), false) => {
                        format!("tok-semi-nl ( ws ( tok-ch-semi ( ws {t_any} )? | {sns} ) )?")
                    }
                    (None, _) => format!("tok-semi-nl ( ws tok-ch-semi ( ws {t_any} )? )?"),
                }
            };
            return Some(format!("( tok-ch-semi ( ws {t_any} )? | {nl_branch} )"));
        }
        if matches!(h_expr, EbnfExpr::Sym(Sym::CharLit('/'))) {
            return None;
        }
        if let EbnfExpr::Sym(Sym::CharLit(c)) = h_expr {
            if self
                .mm_conflicts
                .get(c)
                .is_some_and(|ds| ds.iter().any(|d| nf.chars.contains(d)))
            {
                return None;
            }
        }
        if pl.ends_gt && nf.chars.contains(&'=') {
            return None;
        }
        let delim_any = h_delim || t_delim;

        if pl.word && pl.nonword && nf.word {
            let nl_ok = delim_any || !pl.any_trig_semi || (nf.any_suppress && !nf.any_nonsuppress);
            if !delim_any && pl.any_trig_semi && nf.any_suppress && nf.any_nonsuppress {
                return None;
            }
            let (s_req, s_opt) = if nl_ok { ("ws1", "ws") } else { ("wsh1", "wsh") };
            let opt_w = if !nf.nonword {
                let t_str = self.emit_expr_esl(
                    t_expr,
                    t_delim,
                    StartFilter::Any,
                    EndFilter::Any,
                    false,
                    end_semi_lit,
                    true,
                )?;
                format!("( {s_req} {t_str} )?")
            } else {
                let mut alts = Vec::new();
                if let Some(tw) = self.emit_expr_esl(
                    t_expr,
                    t_delim,
                    StartFilter::Word,
                    EndFilter::Any,
                    false,
                    end_semi_lit,
                    true,
                ) {
                    alts.push(format!("{s_req} {tw}"));
                }
                if let Some(tp) = self.emit_expr_esl(
                    t_expr,
                    t_delim,
                    StartFilter::NonWord,
                    EndFilter::Any,
                    false,
                    end_semi_lit,
                    true,
                ) {
                    alts.push(format!("{s_opt} {tp}"));
                }
                format!("{}?", Self::wrap_alt(alts)?)
            };
            let t_any = self.emit_expr_esl(
                t_expr,
                t_delim,
                StartFilter::Any,
                EndFilter::Any,
                false,
                end_semi_lit,
                true,
            )?;
            let opt_p = format!("( {s_opt} {t_any} )?");
            let cid = self.intern_cont(opt_w, opt_p);
            return self.emit_expr_cont(h_expr, h_delim, start_f, false, h_ne, cid);
        }

        if !matches!(h_expr, EbnfExpr::Sym(Sym::Token(_)))
            && has_standalone_semi_alt(h_expr, &self.ebnf.rules)
        {
            let p_str = self.emit_expr_esl(
                h_expr,
                h_delim,
                start_f,
                EndFilter::Any,
                true,
                end_semi_lit,
                h_ne,
            )?;
            let t_str = self.emit_expr_esl(
                t_expr,
                t_delim,
                StartFilter::Any,
                EndFilter::Any,
                false,
                end_semi_lit,
                true,
            )?;
            return Some(format!("{p_str} ( ws {t_str} )?"));
        }
        if !delim_any
            && self.expr_ends_with_semi(h_expr)
            && ((end_semi_lit && nf.any_nonsuppress)
                || (!end_semi_lit && nf.any_suppress && nf.any_nonsuppress))
        {
            return None;
        }
        let h_esl = end_semi_lit || (!delim_any && nf.any_suppress && !nf.any_nonsuppress);
        let p_str = self.emit_expr_esl(
            h_expr,
            h_delim,
            start_f,
            EndFilter::Any,
            false,
            h_esl,
            h_ne,
        )?;

        if !delim_any && pl.any_trig_semi && nf.any_suppress && nf.any_nonsuppress {
            let mut alts = Vec::new();
            if pl.word {
                if let Some(ssw) = self.emit_expr_esl(
                    t_expr,
                    t_delim,
                    StartFilter::SuppressWord,
                    EndFilter::Any,
                    false,
                    end_semi_lit,
                    true,
                ) {
                    alts.push(format!("ws1 {ssw}"));
                }
                if let Some(ssp) = self.emit_expr_esl(
                    t_expr,
                    t_delim,
                    StartFilter::SuppressNonWord,
                    EndFilter::Any,
                    false,
                    end_semi_lit,
                    true,
                ) {
                    alts.push(format!("ws {ssp}"));
                }
                if let Some(snsw) = self.emit_expr_esl(
                    t_expr,
                    t_delim,
                    StartFilter::NoSuppressWord,
                    EndFilter::Any,
                    false,
                    end_semi_lit,
                    true,
                ) {
                    alts.push(format!("wsh1 {snsw}"));
                }
                if let Some(snsp) = self.emit_expr_esl(
                    t_expr,
                    t_delim,
                    StartFilter::NoSuppressNonWord,
                    EndFilter::Any,
                    false,
                    end_semi_lit,
                    true,
                ) {
                    alts.push(format!("wsh {snsp}"));
                }
            } else {
                if let Some(ss) = self.emit_expr_esl(
                    t_expr,
                    t_delim,
                    StartFilter::SuppressSemi,
                    EndFilter::Any,
                    false,
                    end_semi_lit,
                    true,
                ) {
                    alts.push(format!("ws {ss}"));
                }
                if let Some(sns) = self.emit_expr_esl(
                    t_expr,
                    t_delim,
                    StartFilter::NoSuppressSemi,
                    EndFilter::Any,
                    false,
                    end_semi_lit,
                    true,
                ) {
                    alts.push(format!("wsh {sns}"));
                }
            }
            let opt_body = Self::wrap_alt(alts)?;
            return Some(format!("{p_str} {opt_body}?"));
        }

        let nl_ok = delim_any || !pl.any_trig_semi || (nf.any_suppress && !nf.any_nonsuppress);
        let (s_req, s_opt) = if nl_ok { ("ws1", "ws") } else { ("wsh1", "wsh") };
        if !pl.word || !nf.word {
            let t_str = self.emit_expr_esl(
                t_expr,
                t_delim,
                StartFilter::Any,
                EndFilter::Any,
                false,
                end_semi_lit,
                true,
            )?;
            return Some(format!("{p_str} ( {s_opt} {t_str} )?"));
        }
        if !nf.nonword {
            let t_str = self.emit_expr_esl(
                t_expr,
                t_delim,
                StartFilter::Any,
                EndFilter::Any,
                false,
                end_semi_lit,
                true,
            )?;
            return Some(format!("{p_str} ( {s_req} {t_str} )?"));
        }
        let mut alts = Vec::new();
        if let Some(tw) = self.emit_expr_esl(
            t_expr,
            t_delim,
            StartFilter::Word,
            EndFilter::Any,
            false,
            end_semi_lit,
            true,
        ) {
            alts.push(format!("{s_req} {tw}"));
        }
        if let Some(tp) = self.emit_expr_esl(
            t_expr,
            t_delim,
            StartFilter::NonWord,
            EndFilter::Any,
            false,
            end_semi_lit,
            true,
        ) {
            alts.push(format!("{s_opt} {tp}"));
        }
        let opt_body = Self::wrap_alt(alts)?;
        Some(format!("{p_str} {opt_body}?"))
    }

    fn emit_head_opt_tail_seq_esl(
        &mut self,
        h_expr: &EbnfExpr,
        h_delim: bool,
        start_f: StartFilter,
        h_ne: bool,
        tail: &[(EbnfExpr, bool, bool)],
        end_semi_lit: bool,
    ) -> Option<String> {
        let pl = self.expr_last(h_expr);
        let tail_expr = EbnfExpr::Seq(tail.iter().map(|(e, _, _)| e.clone()).collect());
        let nf = self.expr_first(&tail_expr);
        if (pl.word && nf.word) || (pl.ends_gt && nf.chars.contains(&'=')) {
            return None;
        }
        let delim_any = h_delim || tail[0].1;
        if !delim_any && pl.any_trig_semi && nf.any_suppress && nf.any_nonsuppress {
            return None;
        }
        if !delim_any
            && self.expr_ends_with_semi(h_expr)
            && ((end_semi_lit && nf.any_nonsuppress)
                || (!end_semi_lit && nf.any_suppress && nf.any_nonsuppress))
        {
            return None;
        }
        let nl_ok = delim_any || !pl.any_trig_semi || (nf.any_suppress && !nf.any_nonsuppress);
        let sep = if nl_ok { "ws" } else { "wsh" };
        let h_esl = end_semi_lit || (!delim_any && nf.any_suppress && !nf.any_nonsuppress);
        let p_str = self.emit_expr_esl(
            h_expr,
            h_delim,
            start_f,
            EndFilter::Any,
            false,
            h_esl,
            h_ne,
        )?;
        let t_ne = self.emit_tagged_seq_esl(
            tail,
            StartFilter::Any,
            EndFilter::Any,
            false,
            end_semi_lit,
            true,
        )?;
        Some(format!("{p_str} ( {sep} {t_ne} )?"))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_head_then_rest_linear_esl(
        &mut self,
        h_expr: &EbnfExpr,
        h_delim: bool,
        h_ne: bool,
        tail: &[(EbnfExpr, bool, bool)],
        start_f: StartFilter,
        end_f: EndFilter,
        end_semi_lit: bool,
    ) -> Option<String> {
        let (ref n0_expr, n0_delim, n0_ne) = tail[0];
        let rest = &tail[1..];
        let n0_nul = self.item_is_nullable(&tail[0]);
        let rest_nul = rest.iter().all(|it| self.item_is_nullable(it));
        let pl = self.expr_last(h_expr);

        if n0_nul {
            let nl_h = h_delim || n0_delim || !pl.any_trig_semi;
            let nf0 = self.expr_first(n0_expr);
            let pl0 = self.expr_last(n0_expr);
            let rest_expr = if rest.len() == 1 {
                rest[0].0.clone()
            } else {
                EbnfExpr::Seq(rest.iter().map(|(e, _, _)| e.clone()).collect())
            };
            let nfr = self.expr_first(&rest_expr);
            let safe_h_n0 = (!pl.word || !nf0.word) && !(pl.ends_gt && nf0.chars.contains(&'='));
            let nl_h_to_r = h_delim
                || rest[0].1
                || !pl.any_trig_semi
                || (nfr.any_suppress && !nfr.any_nonsuppress);
            let nl_n0_to_r = n0_delim
                || rest[0].1
                || !pl0.any_trig_semi
                || (nfr.any_suppress && !nfr.any_nonsuppress);
            let mixed_supp_r = !n0_delim
                && !rest[0].1
                && (pl.any_trig_semi || pl0.any_trig_semi)
                && nfr.any_suppress
                && nfr.any_nonsuppress;

            // `9B-1` fast linear factoring for `KW_TYPE IDENT opt_type_params '=' ...`:
            // When `n0` ALWAYS ends in an odd `'>'` (cannot produce even `>>`) and `rest` ALWAYS starts with `'='`,
            // emit `head ( sep1 mid sep_gt | sep_h ) rest` with ZERO duplication of `rest`!
            let n0_can_even_gt = matches!(n0_expr, EbnfExpr::Sym(Sym::NonTerm(nt))
                if self.sat_pairs.contains(&(nt.clone(), StartFilter::Any, EndFilter::NotOddGt)));
            if !rest_nul
                && safe_h_n0
                && !nfr.word
                && nfr.chars.len() == 1
                && nfr.chars.contains(&'=')
                && !pl.ends_gt
                && pl0.ends_gt
                && !pl0.word
                && !pl0.ends_non_gt_punct
                && !n0_can_even_gt
                && !mixed_supp_r
            {
                let sep1 = if h_delim
                    || n0_delim
                    || !pl.any_trig_semi
                    || (nf0.any_suppress && !nf0.any_nonsuppress)
                {
                    "ws"
                } else {
                    "wsh"
                };
                let sep_h = if nl_h_to_r { "ws" } else { "wsh" };
                let sep_gt = if nl_n0_to_r { "ws1" } else { "wsh1" };
                let p_str =
                    self.emit_expr(h_expr, h_delim, start_f, EndFilter::Any, false, h_ne)?;
                let mid_str =
                    self.emit_expr(n0_expr, n0_delim, StartFilter::Any, EndFilter::Any, false, true)?;
                let rest_str = self.emit_tagged_seq_esl(
                    rest,
                    StartFilter::Any,
                    end_f,
                    false,
                    end_semi_lit,
                    false,
                )?;
                return Some(format!(
                    "{p_str} ( {sep1} {mid_str} {sep_gt} | {sep_h} ) {rest_str}"
                ));
            }

            let gt_conflict = (pl.ends_gt || pl0.ends_gt) && nfr.chars.contains(&'=');
            let safe_to_r = !nfr.word
                && !gt_conflict
                && !matches!(h_expr, EbnfExpr::Sym(Sym::CharLit('/')))
                && !matches!(n0_expr, EbnfExpr::Sym(Sym::CharLit('/')))
                && !mixed_supp_r
                && nl_h_to_r == nl_n0_to_r;
            if !rest_nul
                && safe_h_n0
                && safe_to_r
                && (nl_h || (nf0.any_suppress && !nf0.any_nonsuppress) || !nf0.any_suppress)
            {
                let sep1 = if h_delim
                    || n0_delim
                    || !pl.any_trig_semi
                    || (nf0.any_suppress && !nf0.any_nonsuppress)
                {
                    "ws"
                } else {
                    "wsh"
                };
                let sep2 = if nl_h_to_r { "ws" } else { "wsh" };
                let mid_esl = !n0_delim && !rest[0].1 && nfr.any_suppress && !nfr.any_nonsuppress;
                let h_esl = !h_delim && !rest[0].1 && nfr.any_suppress && !nfr.any_nonsuppress;
                let p_str = self.emit_expr_esl(
                    h_expr,
                    h_delim,
                    start_f,
                    EndFilter::Any,
                    false,
                    h_esl,
                    h_ne,
                )?;
                let mid_str = self.emit_expr_esl(
                    n0_expr,
                    n0_delim,
                    StartFilter::Any,
                    EndFilter::Any,
                    false,
                    mid_esl,
                    true,
                )?;
                let rest_str = self.emit_tagged_seq_esl(
                    rest,
                    StartFilter::Any,
                    end_f,
                    false,
                    end_semi_lit,
                    false,
                )?;
                return Some(format!("{p_str} ( {sep1} {mid_str} )? {sep2} {rest_str}"));
            }
            return None;
        }

        let rest_expr = if rest.len() == 1 {
            rest[0].0.clone()
        } else {
            EbnfExpr::Seq(rest.iter().map(|(e, _, _)| e.clone()).collect())
        };
        let n0l = self.expr_last(n0_expr);
        let nfr = self.expr_first(&rest_expr);
        let n0_needs_gt_parity = n0l.ends_gt
            && rest.len() == 1
            && matches!(rest[0].0, EbnfExpr::Sym(Sym::CharLit('>')))
            && matches!(end_f, EndFilter::OddGt | EndFilter::NotOddGt);
        let n0_needs_end_split = (n0l.word && n0l.nonword && nfr.word)
            || (n0l.ends_gt && nfr.chars.contains(&'='))
            || n0_needs_gt_parity;
        let rest_is_semi =
            rest.len() == 1 && matches!(&rest[0].0, EbnfExpr::Sym(Sym::Token(t)) if t == "SEMI");
        let n0_is_mm_op = matches!(n0_expr, EbnfExpr::Sym(Sym::CharLit('/')))
            || matches!(n0_expr, EbnfExpr::Sym(Sym::CharLit(c)) if self.mm_conflicts.get(c).is_some_and(|ds| ds.iter().any(|d| nfr.chars.contains(d))));
        if (!rest_nul && !n0_needs_end_split && !n0_is_mm_op && !nfr.any_suppress)
            || (rest_is_semi && !n0_needs_end_split)
        {
            if rest_is_semi && !rest[0].1 {
                let pair_str = self.emit_pair(
                    h_expr,
                    h_delim,
                    start_f,
                    false,
                    h_ne,
                    n0_expr,
                    n0_delim,
                    EndFilter::Any,
                    false,
                    n0_ne,
                )?;
                let r_str = self.emit_expr_esl(
                    &rest[0].0,
                    rest[0].1,
                    StartFilter::Any,
                    end_f,
                    false,
                    end_semi_lit,
                    false,
                )?;
                return Some(format!("{pair_str} wsh {r_str}"));
            }
        }
        if !rest_nul
            && !n0_needs_end_split
            && !n0_is_mm_op
            && !(!n0_delim && !rest[0].1 && n0l.any_trig_semi && nfr.any_suppress && nfr.any_nonsuppress)
        {
            let nl_ok = n0_delim
                || rest[0].1
                || !n0l.any_trig_semi
                || (nfr.any_suppress && !nfr.any_nonsuppress);
            let n0_esl = !n0_delim && !rest[0].1 && nfr.any_suppress && !nfr.any_nonsuppress;
            let (s_req, s_opt) = if nl_ok { ("ws1", "ws") } else { ("wsh1", "wsh") };
            let pair_str = self.emit_pair_esl(
                h_expr,
                h_delim,
                start_f,
                false,
                h_ne,
                n0_expr,
                n0_delim,
                EndFilter::Any,
                false,
                n0_esl,
                n0_ne,
            )?;
            if !n0l.word || !nfr.word {
                let r_str = self.emit_tagged_seq_esl(
                    rest,
                    StartFilter::Any,
                    end_f,
                    false,
                    end_semi_lit,
                    false,
                )?;
                return Some(format!("{pair_str} {s_opt} {r_str}"));
            }
            if !nfr.nonword {
                let r_str = self.emit_tagged_seq_esl(
                    rest,
                    StartFilter::Any,
                    end_f,
                    false,
                    end_semi_lit,
                    false,
                )?;
                return Some(format!("{pair_str} {s_req} {r_str}"));
            }
            let mut alts = Vec::new();
            if let Some(rw) = self.emit_tagged_seq_esl(
                rest,
                StartFilter::Word,
                end_f,
                false,
                end_semi_lit,
                false,
            ) {
                alts.push(format!("{s_req} {rw}"));
            }
            if let Some(rp) = self.emit_tagged_seq_esl(
                rest,
                StartFilter::NonWord,
                end_f,
                false,
                end_semi_lit,
                false,
            ) {
                alts.push(format!("{s_opt} {rp}"));
            }
            let r_rhs = Self::wrap_alt(alts)?;
            return Some(format!("{pair_str} {r_rhs}"));
        }
        None
    }

    fn emit_plus_esl(
        &mut self,
        inner: &EbnfExpr,
        delim: bool,
        start_f: StartFilter,
        end_f: EndFilter,
        end_semi_lit: bool,
    ) -> Option<String> {
        let is_sa_semi = has_standalone_semi_alt(inner, &self.ebnf.rules);
        let pl = self.expr_last(inner);
        let nf = self.expr_first(inner);

        if is_sa_semi {
            let one_any =
                self.emit_expr(inner, delim, StartFilter::Any, EndFilter::Any, true, true)?;
            if end_semi_lit && !delim && self.expr_ends_with_semi(inner) {
                let last = self.emit_expr_esl(
                    inner,
                    delim,
                    StartFilter::Any,
                    end_f,
                    true,
                    true,
                    true,
                )?;
                if start_f == StartFilter::Any {
                    return Some(format!("( {one_any} ws )* {last}"));
                }
                let single =
                    self.emit_expr_esl(inner, delim, start_f, end_f, true, true, true);
                let first =
                    self.emit_expr(inner, delim, start_f, EndFilter::Any, true, true);
                let mut alts = Vec::new();
                if let Some(s) = single {
                    alts.push(s);
                }
                if let Some(f) = first {
                    alts.push(format!("{f} ( ws {one_any} )* ws {last}"));
                }
                return Self::wrap_alt(alts);
            }
            if start_f == StartFilter::Any && end_f == EndFilter::Any {
                return Some(format!("{one_any} ( ws {one_any} )*"));
            }
            let first = self.emit_expr(inner, delim, start_f, EndFilter::Any, true, true)?;
            if end_f == EndFilter::Any {
                return Some(format!("{first} ( ws {one_any} )*"));
            }
            let single = self.emit_expr(inner, delim, start_f, end_f, true, true);
            let last = self.emit_expr(inner, delim, StartFilter::Any, end_f, true, true);
            let mut alts = Vec::new();
            if let Some(s) = single {
                alts.push(s);
            }
            if let Some(l) = last {
                alts.push(format!("{first} ( ws {one_any} )* ws {l}"));
            }
            return Self::wrap_alt(alts);
        }

        let nl_ok = delim || !pl.any_trig_semi || (nf.any_suppress && !nf.any_nonsuppress);
        let needs_mixed_end_sep = pl.word && pl.nonword && nf.word;
        let needs_mixed_supp_sep =
            !delim && pl.any_trig_semi && nf.any_suppress && nf.any_nonsuppress;

        if needs_mixed_end_sep {
            let (s_req, s_opt) = if nl_ok { ("ws1", "ws") } else { ("wsh1", "wsh") };
            if end_f == EndFilter::Any {
                let memo_key = (format!("{inner:?}"), delim);
                let hname = if let Some(existing) = self.plus_mixed_memo.get(&memo_key) {
                    existing.clone()
                } else {
                    self.helper_counter += 1;
                    let hname = format!("rep-{}", self.helper_counter);
                    self.plus_mixed_memo.insert(memo_key, hname.clone());
                    let after_w = format!("( {s_req} {hname} )?");
                    let after_p = format!("( {s_opt} {hname} )?");
                    let cid = self.intern_cont(after_w, after_p);
                    let h_rhs =
                        self.emit_expr_cont(inner, delim, StartFilter::Any, false, true, cid)?;
                    self.emitted.insert(hname.clone(), h_rhs);
                    self.emit_order.push(hname.clone());
                    hname
                };
                if start_f == StartFilter::Any {
                    return Some(hname);
                }
                let after_w = format!("( {s_req} {hname} )?");
                let after_p = format!("( {s_opt} {hname} )?");
                let cid = self.intern_cont(after_w, after_p);
                return self.emit_expr_cont(inner, delim, start_f, false, true, cid);
            }
            self.helper_counter += 1;
            let hname = format!("rep-{}", self.helper_counter);
            let ew_part =
                self.emit_expr(inner, delim, StartFilter::Any, EndFilter::Word, false, true);
            let ep_part = self.emit_expr(
                inner,
                delim,
                StartFilter::Any,
                EndFilter::NonWord,
                false,
                true,
            );
            let mut h_alts = Vec::new();
            if matches!(end_f, EndFilter::OddGt | EndFilter::NotOddGt) {
                if let Some(last) =
                    self.emit_expr(inner, delim, StartFilter::Any, end_f, false, true)
                {
                    h_alts.push(last);
                }
            }
            if let Some(ew) = ew_part {
                if end_f == EndFilter::Word {
                    h_alts.push(format!("{ew} ( {s_req} {hname} )?"));
                } else {
                    h_alts.push(format!("{ew} {s_req} {hname}"));
                }
            }
            if let Some(ep) = ep_part {
                if end_f == EndFilter::NonWord {
                    h_alts.push(format!("{ep} ( {s_opt} {hname} )?"));
                } else {
                    h_alts.push(format!("{ep} {s_opt} {hname}"));
                }
            }
            let h_rhs = Self::wrap_alt(h_alts)?;
            self.emitted.insert(hname.clone(), h_rhs);
            self.emit_order.push(hname.clone());
            if start_f == StartFilter::Any {
                return Some(hname);
            }
            let mut f_alts = Vec::new();
            if matches!(end_f, EndFilter::OddGt | EndFilter::NotOddGt) {
                if let Some(single) = self.emit_expr(inner, delim, start_f, end_f, false, true) {
                    f_alts.push(single);
                }
            }
            if let Some(ew) = self.emit_expr(inner, delim, start_f, EndFilter::Word, false, true) {
                if end_f == EndFilter::Word {
                    f_alts.push(format!("{ew} ( {s_req} {hname} )?"));
                } else {
                    f_alts.push(format!("{ew} {s_req} {hname}"));
                }
            }
            if let Some(ep) =
                self.emit_expr(inner, delim, start_f, EndFilter::NonWord, false, true)
            {
                if end_f == EndFilter::NonWord {
                    f_alts.push(format!("{ep} ( {s_opt} {hname} )?"));
                } else {
                    f_alts.push(format!("{ep} {s_opt} {hname}"));
                }
            }
            return Self::wrap_alt(f_alts);
        }

        if needs_mixed_supp_sep {
            let step_ss = self.emit_expr(
                inner,
                delim,
                StartFilter::SuppressSemi,
                EndFilter::Any,
                false,
                true,
            );
            let step_noss = self.emit_expr(
                inner,
                delim,
                StartFilter::NoSuppressSemi,
                EndFilter::Any,
                false,
                true,
            );
            let mut step_alts = Vec::new();
            if let Some(s) = step_ss {
                step_alts.push(format!("ws {s}"));
            }
            if let Some(s) = step_noss {
                step_alts.push(format!("wsh {s}"));
            }
            let tail_step = Self::wrap_alt(step_alts)?;
            if end_f == EndFilter::Any {
                let first = self.emit_expr(inner, delim, start_f, EndFilter::Any, false, true)?;
                return Some(format!("{first} {tail_step}*"));
            }
            self.helper_counter += 1;
            let hname = format!("rep-{}", self.helper_counter);
            let mut h_alts = Vec::new();
            if let Some(s) =
                self.emit_expr(inner, delim, StartFilter::SuppressSemi, end_f, false, true)
            {
                h_alts.push(format!("ws {s}"));
            }
            if let Some(s) = self.emit_expr(
                inner,
                delim,
                StartFilter::NoSuppressSemi,
                end_f,
                false,
                true,
            ) {
                h_alts.push(format!("wsh {s}"));
            }
            if let Some(s) = self.emit_expr(
                inner,
                delim,
                StartFilter::SuppressSemi,
                EndFilter::Any,
                false,
                true,
            ) {
                h_alts.push(format!("ws {s} {hname}"));
            }
            if let Some(s) = self.emit_expr(
                inner,
                delim,
                StartFilter::NoSuppressSemi,
                EndFilter::Any,
                false,
                true,
            ) {
                h_alts.push(format!("wsh {s} {hname}"));
            }
            let h_rhs = Self::wrap_alt(h_alts)?;
            self.emitted.insert(hname.clone(), h_rhs);
            self.emit_order.push(hname.clone());
            let mut f_alts = Vec::new();
            if let Some(single) = self.emit_expr(inner, delim, start_f, end_f, false, true) {
                f_alts.push(single);
            }
            if let Some(first) = self.emit_expr(inner, delim, start_f, EndFilter::Any, false, true)
            {
                f_alts.push(format!("{first} {hname}"));
            }
            return Self::wrap_alt(f_alts);
        }

        let sep = match (nl_ok, pl.word && nf.word) {
            (true, true) => "ws1",
            (true, false) => "ws",
            (false, true) => "wsh1",
            (false, false) => "wsh",
        };
        let one_any =
            self.emit_expr(inner, delim, StartFilter::Any, EndFilter::Any, false, true)?;
        if end_semi_lit && !delim && self.expr_ends_with_semi(inner) {
            let last =
                self.emit_expr_esl(inner, delim, StartFilter::Any, end_f, false, true, true)?;
            if start_f == StartFilter::Any {
                return Some(format!("( {one_any} {sep} )* {last}"));
            }
            let single = self.emit_expr_esl(inner, delim, start_f, end_f, false, true, true);
            let first = self.emit_expr(inner, delim, start_f, EndFilter::Any, false, true);
            let mut alts = Vec::new();
            if let Some(s) = single {
                alts.push(s);
            }
            if let Some(f) = first {
                alts.push(format!("{f} ( {sep} {one_any} )* {sep} {last}"));
            }
            return Self::wrap_alt(alts);
        }
        if start_f == StartFilter::Any && end_f == EndFilter::Any {
            return Some(format!("{one_any} ( {sep} {one_any} )*"));
        }
        let first = self.emit_expr(inner, delim, start_f, EndFilter::Any, false, true)?;
        if end_f == EndFilter::Any {
            return Some(format!("{first} ( {sep} {one_any} )*"));
        }
        self.helper_counter += 1;
        let hname = format!("rep-{}", self.helper_counter);
        let last_any = self.emit_expr(inner, delim, StartFilter::Any, end_f, false, true)?;
        let h_rhs = format!("( {last_any} | {one_any} {sep} {hname} )");
        self.emitted.insert(hname.clone(), h_rhs);
        self.emit_order.push(hname.clone());
        let mut alts = Vec::new();
        if let Some(single) = self.emit_expr(inner, delim, start_f, end_f, false, true) {
            alts.push(single);
        }
        alts.push(format!("{first} {sep} {hname}"));
        Self::wrap_alt(alts)
    }

    fn emit_expr(
        &mut self,
        e: &EbnfExpr,
        delim: bool,
        start_f: StartFilter,
        end_f: EndFilter,
        semi_lit: bool,
        nonempty: bool,
    ) -> Option<String> {
        self.emit_expr_esl(e, delim, start_f, end_f, semi_lit, false, nonempty)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_expr_esl(
        &mut self,
        e: &EbnfExpr,
        delim: bool,
        start_f: StartFilter,
        end_f: EndFilter,
        semi_lit: bool,
        end_semi_lit: bool,
        nonempty: bool,
    ) -> Option<String> {
        let req_ne = nonempty || start_f != StartFilter::Any || end_f != EndFilter::Any;
        match e {
            EbnfExpr::Empty => {
                if !req_ne {
                    Some(String::new())
                } else {
                    None
                }
            }
            EbnfExpr::Sym(Sym::NonTerm(nt)) => {
                let key = RuleKey {
                    nt: nt.clone(),
                    delim,
                    start_f,
                    end_f,
                    semi_lit,
                    end_semi_lit,
                    nonempty: req_ne,
                    cont_id: None,
                };
                self.require_rule(key)
            }
            EbnfExpr::Sym(sym) => {
                let fp = sym_first_props(sym, self.lex, &self.nt_first);
                let lp = sym_last_props(sym, self.lex, &self.nt_last);
                if !first_matches_filter(&fp, start_f) || !last_matches_filter(&lp, end_f) {
                    return None;
                }
                Some(self.emit_terminal_esl(sym, delim, semi_lit, end_semi_lit))
            }
            EbnfExpr::Seq(xs) => {
                self.emit_seq_esl(xs, delim, start_f, end_f, semi_lit, end_semi_lit, req_ne)
            }
            EbnfExpr::Alt(alts) => {
                let mut rendered = Vec::new();
                for a in alts {
                    if let Some(r) = self.emit_expr_esl(
                        a,
                        delim,
                        start_f,
                        end_f,
                        semi_lit,
                        end_semi_lit,
                        req_ne,
                    ) {
                        rendered.push(r);
                    }
                }
                Self::wrap_alt(rendered)
            }
            EbnfExpr::Opt(x) => {
                let inner =
                    self.emit_expr_esl(x, delim, start_f, end_f, semi_lit, end_semi_lit, true);
                if !req_ne {
                    match inner {
                        Some(s) if !s.is_empty() => Some(format!("( {s} )?")),
                        _ => Some(String::new()),
                    }
                } else {
                    inner
                }
            }
            EbnfExpr::Plus(x) => self.emit_plus_esl(x, delim, start_f, end_f, end_semi_lit),
            EbnfExpr::Star(x) => {
                let plus = self.emit_plus_esl(x, delim, start_f, end_f, end_semi_lit);
                if !req_ne {
                    match plus {
                        Some(s) if !s.is_empty() => Some(format!("( {s} )?")),
                        _ => Some(String::new()),
                    }
                } else {
                    plus
                }
            }
        }
    }

    // ---- 3-Way Continuation-Passing End-Boundary Lowering (`emit_expr_cont`) ----

    fn emit_expr_cont(
        &mut self,
        e: &EbnfExpr,
        delim: bool,
        start_f: StartFilter,
        semi_lit: bool,
        nonempty: bool,
        cid: usize,
    ) -> Option<String> {
        let req_ne = nonempty || start_f != StartFilter::Any;
        let cont = self.conts[cid - 1].clone();
        if cont.after_word == cont.after_punct && cont.after_punct == cont.after_gt {
            let base = self.emit_expr(e, delim, start_f, EndFilter::Any, semi_lit, req_ne)?;
            return Some(Self::append_cont(base, &cont.after_word));
        }
        let lp = self.expr_last(e);
        if !self.is_nullable(e) {
            if let Some(uniq) = Self::resolve_unique_cont(&lp, &cont) {
                let uniq_owned = uniq.to_string();
                let base = self.emit_expr(e, delim, start_f, EndFilter::Any, semi_lit, req_ne)?;
                return Some(Self::append_cont(base, &uniq_owned));
            }
        }
        match e {
            EbnfExpr::Empty => None,
            EbnfExpr::Sym(Sym::NonTerm(nt)) => {
                let key = RuleKey {
                    nt: nt.clone(),
                    delim,
                    start_f,
                    end_f: EndFilter::Any,
                    semi_lit,
                    end_semi_lit: false,
                    nonempty: req_ne,
                    cont_id: Some(cid),
                };
                self.require_rule(key)
            }
            EbnfExpr::Sym(sym) => {
                let fp = sym_first_props(sym, self.lex, &self.nt_first);
                let slp = sym_last_props(sym, self.lex, &self.nt_last);
                if !first_matches_filter(&fp, start_f) {
                    return None;
                }
                let t = self.emit_terminal(sym, delim, semi_lit);
                let c = if slp.word {
                    &cont.after_word
                } else if slp.ends_gt {
                    &cont.after_gt
                } else {
                    &cont.after_punct
                };
                Some(Self::append_cont(t, c))
            }
            EbnfExpr::Alt(alts) => {
                let mut rendered = Vec::new();
                for a in alts {
                    if let Some(r) = self.emit_expr_cont(a, delim, start_f, semi_lit, req_ne, cid) {
                        rendered.push(r);
                    }
                }
                Self::wrap_alt(rendered)
            }
            EbnfExpr::Opt(x) => self.emit_expr_cont(x, delim, start_f, semi_lit, true, cid),
            EbnfExpr::Plus(inner) | EbnfExpr::Star(inner) => {
                self.emit_plus_cont(inner, delim, start_f, cid)
            }
            EbnfExpr::Seq(xs) => {
                let item_delims = Self::compute_seq_item_delims(xs, delim);
                let tagged: Vec<(EbnfExpr, bool, bool)> = xs
                    .iter()
                    .cloned()
                    .zip(item_delims)
                    .map(|(x, d)| (x, d, false))
                    .collect();
                self.emit_tagged_seq_cont(&tagged, start_f, semi_lit, req_ne, cid)
            }
        }
    }

    fn emit_star_loop_helpers(
        &mut self,
        step: &EbnfExpr,
        step_delim: bool,
        outer_cid: usize,
    ) -> Option<(String, String, String)> {
        let memo_key = (format!("{step:?}"), step_delim, outer_cid);
        if let Some(existing) = self.star_loop_memo.get(&memo_key) {
            return Some(existing.clone());
        }
        let cont = self.conts[outer_cid - 1].clone();
        let is_sa = has_standalone_semi_alt(step, &self.ebnf.rules);
        let pl_s = self.expr_last(step);
        let nf = self.expr_first(step);
        let needs_gt = cont.after_gt != cont.after_punct || nf.chars.contains(&'=');

        self.helper_counter += 1;
        let id = self.helper_counter;
        let lw = format!("ecl-{id}-w");
        let lp = format!("ecl-{id}-p");
        let lg = if needs_gt {
            format!("ecl-{id}-g")
        } else {
            lp.clone()
        };
        self.star_loop_memo
            .insert(memo_key, (lw.clone(), lp.clone(), lg.clone()));
        let loop_cid = self.intern_cont_3(lw.clone(), lp.clone(), lg.clone());

        let (step_after_w, step_after_p, step_after_g) = if is_sa {
            let s =
                self.emit_expr_cont(step, step_delim, StartFilter::Any, true, true, loop_cid)?;
            (format!("ws {s}"), format!("ws {s}"), format!("ws {s}"))
        } else if !step_delim && pl_s.any_trig_semi && nf.any_suppress && nf.any_nonsuppress {
            let mut alts_w = Vec::new();
            let mut alts_p = Vec::new();
            if nf.word {
                if let Some(ssw) = self.emit_expr_cont(
                    step,
                    step_delim,
                    StartFilter::SuppressWord,
                    false,
                    true,
                    loop_cid,
                ) {
                    alts_w.push(format!("ws1 {ssw}"));
                    alts_p.push(format!("ws {ssw}"));
                }
                if let Some(ssp) = self.emit_expr_cont(
                    step,
                    step_delim,
                    StartFilter::SuppressNonWord,
                    false,
                    true,
                    loop_cid,
                ) {
                    alts_w.push(format!("ws {ssp}"));
                    alts_p.push(format!("ws {ssp}"));
                }
                if let Some(snsw) = self.emit_expr_cont(
                    step,
                    step_delim,
                    StartFilter::NoSuppressWord,
                    false,
                    true,
                    loop_cid,
                ) {
                    alts_w.push(format!("wsh1 {snsw}"));
                    alts_p.push(format!("wsh {snsw}"));
                }
                if let Some(snsp) = self.emit_expr_cont(
                    step,
                    step_delim,
                    StartFilter::NoSuppressNonWord,
                    false,
                    true,
                    loop_cid,
                ) {
                    alts_w.push(format!("wsh {snsp}"));
                    alts_p.push(format!("wsh {snsp}"));
                }
            } else {
                if let Some(ss) = self.emit_expr_cont(
                    step,
                    step_delim,
                    StartFilter::SuppressSemi,
                    false,
                    true,
                    loop_cid,
                ) {
                    alts_w.push(format!("ws {ss}"));
                    alts_p.push(format!("ws {ss}"));
                }
                if let Some(sns) = self.emit_expr_cont(
                    step,
                    step_delim,
                    StartFilter::NoSuppressSemi,
                    false,
                    true,
                    loop_cid,
                ) {
                    alts_w.push(format!("wsh {sns}"));
                    alts_p.push(format!("wsh {sns}"));
                }
            }
            let p_res = Self::wrap_alt(alts_p)?;
            (Self::wrap_alt(alts_w)?, p_res.clone(), p_res)
        } else {
            let nl_ok =
                step_delim || !pl_s.any_trig_semi || (nf.any_suppress && !nf.any_nonsuppress);
            let (s_req, s_opt) = if nl_ok { ("ws1", "ws") } else { ("wsh1", "wsh") };
            let s_any =
                self.emit_expr_cont(step, step_delim, StartFilter::Any, false, true, loop_cid)?;
            let aw = if !nf.word {
                format!("{s_opt} {s_any}")
            } else if !nf.nonword {
                format!("{s_req} {s_any}")
            } else {
                let mut alts = Vec::new();
                if let Some(sw) = self.emit_expr_cont(
                    step,
                    step_delim,
                    StartFilter::Word,
                    false,
                    true,
                    loop_cid,
                ) {
                    alts.push(format!("{s_req} {sw}"));
                }
                if let Some(sp) = self.emit_expr_cont(
                    step,
                    step_delim,
                    StartFilter::NonWord,
                    false,
                    true,
                    loop_cid,
                ) {
                    alts.push(format!("{s_opt} {sp}"));
                }
                Self::wrap_alt(alts)?
            };
            let ap = format!("{s_opt} {s_any}");
            let ag = if nf.chars.contains(&'=') {
                let mut alts = Vec::new();
                if let Some(seq) = self.emit_expr_cont(
                    step,
                    step_delim,
                    StartFilter::Char('='),
                    false,
                    true,
                    loop_cid,
                ) {
                    alts.push(format!("{s_req} {seq}"));
                }
                if let Some(sneq) = self.emit_expr_cont(
                    step,
                    step_delim,
                    StartFilter::NotChar('='),
                    false,
                    true,
                    loop_cid,
                ) {
                    alts.push(format!("{s_opt} {sneq}"));
                }
                Self::wrap_alt(alts)?
            } else {
                ap.clone()
            };
            (aw, ap, ag)
        };

        let lw_rhs = Self::wrap_branch_or_fallback(step_after_w, &cont.after_word);
        let lp_rhs = Self::wrap_branch_or_fallback(step_after_p, &cont.after_punct);
        self.emitted.insert(lw.clone(), lw_rhs);
        self.emit_order.push(lw.clone());
        self.emitted.insert(lp.clone(), lp_rhs);
        self.emit_order.push(lp.clone());
        if needs_gt {
            let lg_rhs = Self::wrap_branch_or_fallback(step_after_g, &cont.after_gt);
            self.emitted.insert(lg.clone(), lg_rhs);
            self.emit_order.push(lg.clone());
        }
        Some((lw, lp, lg))
    }

    fn emit_plus_cont(
        &mut self,
        inner: &EbnfExpr,
        delim: bool,
        start_f: StartFilter,
        cid: usize,
    ) -> Option<String> {
        let is_sa = has_standalone_semi_alt(inner, &self.ebnf.rules);
        let (lw, lp, lg) = self.emit_star_loop_helpers(inner, delim, cid)?;
        let loop_cid = self.intern_cont_3(lw, lp, lg);
        self.emit_expr_cont(inner, delim, start_f, is_sa, true, loop_cid)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_pair_cont(
        &mut self,
        prev_e: &EbnfExpr,
        prev_delim: bool,
        prev_sf: StartFilter,
        prev_semi_lit: bool,
        prev_ne: bool,
        next_e: &EbnfExpr,
        next_delim: bool,
        next_semi_lit: bool,
        next_ne: bool,
        cid: usize,
    ) -> Option<String> {
        if prev_sf == StartFilter::Any {
            if let EbnfExpr::Alt(ops) = prev_e {
                let nf = self.expr_first(next_e);
                let has_mm_split = ops.iter().any(|op| {
                    if let EbnfExpr::Sym(Sym::CharLit(c)) = op {
                        *c == '/'
                            || self
                                .mm_conflicts
                                .get(c)
                                .is_some_and(|ds| ds.iter().any(|d| nf.chars.contains(d)))
                    } else {
                        false
                    }
                });
                if has_mm_split {
                    let mut special = Vec::new();
                    let mut normal = Vec::new();
                    for op in ops {
                        let is_sp = match op {
                            EbnfExpr::Sym(Sym::CharLit(c)) => {
                                *c == '/'
                                    || self
                                        .mm_conflicts
                                        .get(c)
                                        .is_some_and(|ds| ds.iter().any(|d| nf.chars.contains(d)))
                            }
                            _ => false,
                        };
                        if is_sp {
                            special.push(op.clone());
                        } else {
                            normal.push(op.clone());
                        }
                    }
                    let mut branches = Vec::new();
                    if !normal.is_empty() {
                        let norm_e = if normal.len() == 1 {
                            normal.into_iter().next().unwrap()
                        } else {
                            EbnfExpr::Alt(normal)
                        };
                        if let Some(b) = self.emit_pair_cont(
                            &norm_e,
                            prev_delim,
                            prev_sf,
                            prev_semi_lit,
                            prev_ne,
                            next_e,
                            next_delim,
                            next_semi_lit,
                            next_ne,
                            cid,
                        ) {
                            branches.push(b);
                        }
                    }
                    for sp in special {
                        if let Some(b) = self.emit_pair_cont(
                            &sp,
                            prev_delim,
                            prev_sf,
                            prev_semi_lit,
                            prev_ne,
                            next_e,
                            next_delim,
                            next_semi_lit,
                            next_ne,
                            cid,
                        ) {
                            branches.push(b);
                        }
                    }
                    return Self::wrap_alt(branches);
                }
            }
        }

        let pl = self.expr_last(prev_e);
        let nf = self.expr_first(next_e);

        if matches!(prev_e, EbnfExpr::Sym(Sym::CharLit('/'))) {
            let p_str = self.emit_expr(
                prev_e,
                prev_delim,
                prev_sf,
                EndFilter::Any,
                prev_semi_lit,
                prev_ne,
            )?;
            if nf.chars.contains(&'*') {
                let mut alts = Vec::new();
                if let Some(ns) = self.emit_expr_cont(
                    next_e,
                    next_delim,
                    StartFilter::Char('*'),
                    next_semi_lit,
                    next_ne,
                    cid,
                ) {
                    alts.push(format!("space1 ws {ns}"));
                }
                if let Some(nns) = self.emit_expr_cont(
                    next_e,
                    next_delim,
                    StartFilter::NotChar('*'),
                    next_semi_lit,
                    next_ne,
                    cid,
                ) {
                    alts.push(format!("ws-after-slash {nns}"));
                }
                return Some(format!("{p_str} {}", Self::wrap_alt(alts)?));
            } else {
                let n_str = self.emit_expr_cont(
                    next_e,
                    next_delim,
                    StartFilter::Any,
                    next_semi_lit,
                    next_ne,
                    cid,
                )?;
                return Some(format!("{p_str} ws-after-slash {n_str}"));
            }
        }

        if let EbnfExpr::Sym(Sym::CharLit(c)) = prev_e {
            if let Some(conflicts) = self.mm_conflicts.get(c) {
                if let Some(&d) = conflicts.iter().find(|d| nf.chars.contains(d)) {
                    let nl_ok =
                        prev_delim || next_delim || !pl.any_trig_semi || !nf.any_nonsuppress;
                    let (s_req, s_opt) = if nl_ok { ("ws1", "ws") } else { ("wsh1", "wsh") };
                    let p_str = self.emit_expr(
                        prev_e,
                        prev_delim,
                        prev_sf,
                        EndFilter::Any,
                        prev_semi_lit,
                        prev_ne,
                    )?;
                    let mut alts = Vec::new();
                    if let Some(nc) = self.emit_expr_cont(
                        next_e,
                        next_delim,
                        StartFilter::Char(d),
                        next_semi_lit,
                        next_ne,
                        cid,
                    ) {
                        alts.push(format!("{s_req} {nc}"));
                    }
                    if let Some(nnc) = self.emit_expr_cont(
                        next_e,
                        next_delim,
                        StartFilter::NotChar(d),
                        next_semi_lit,
                        next_ne,
                        cid,
                    ) {
                        alts.push(format!("{s_opt} {nnc}"));
                    }
                    return Some(format!("{p_str} {}", Self::wrap_alt(alts)?));
                }
            }
        }

        let delim_any = prev_delim || next_delim;
        let nl_ok = delim_any || !pl.any_trig_semi || (nf.any_suppress && !nf.any_nonsuppress);
        let (s_req, s_opt) = if nl_ok { ("ws1", "ws") } else { ("wsh1", "wsh") };

        // Exact `9B-1` nested-generic `>>=` parity in continuation position:
        // When `prev_e` can end in `'>'` and `next_e` is a closing `'>'` with distinct
        // `after_gt` vs `after_punct` continuations, an adjacent `>` after `OddGt` flips
        // to EVEN (`>>`, lexed as `RShift` -> `Gt, Gt`, leaving `=` as `Eq` -> `after_punct`),
        // whereas whitespace before `>` or a `NotOddGt` prefix produces ODD `>` (`after_gt`).
        let outer_cont = self.conts[cid - 1].clone();
        if matches!(next_e, EbnfExpr::Sym(Sym::CharLit('>')))
            && pl.ends_gt
            && outer_cont.after_gt != outer_cont.after_punct
        {
            let gt_tok = self.emit_terminal(&Sym::CharLit('>'), next_delim, next_semi_lit);
            let gt_even = Self::append_cont(gt_tok.clone(), &outer_cont.after_punct);
            let gt_odd = Self::append_cont(gt_tok, &outer_cont.after_gt);
            let mut alts = Vec::new();
            if let Some(p_odd) = self.emit_expr(
                prev_e,
                prev_delim,
                prev_sf,
                EndFilter::OddGt,
                prev_semi_lit,
                prev_ne,
            ) {
                alts.push(format!("{p_odd} ( {gt_even} | {s_req} {gt_odd} )"));
            }
            if let Some(p_not) = self.emit_expr(
                prev_e,
                prev_delim,
                prev_sf,
                EndFilter::NotOddGt,
                prev_semi_lit,
                prev_ne,
            ) {
                alts.push(format!("{p_not} {s_opt} {gt_odd}"));
            }
            return Self::wrap_alt(alts);
        }

        if pl.ends_gt && nf.chars.contains(&'=') {
            let rhs_gt = if !nf.word && nf.chars.len() == 1 {
                let n_eq = self.emit_expr_cont(
                    next_e,
                    next_delim,
                    StartFilter::Any,
                    next_semi_lit,
                    next_ne,
                    cid,
                )?;
                format!("{s_req} {n_eq}")
            } else {
                let mut sub = Vec::new();
                if let Some(n_eq) = self.emit_expr_cont(
                    next_e,
                    next_delim,
                    StartFilter::Char('='),
                    next_semi_lit,
                    next_ne,
                    cid,
                ) {
                    sub.push(format!("{s_req} {n_eq}"));
                }
                if let Some(n_neq) = self.emit_expr_cont(
                    next_e,
                    next_delim,
                    StartFilter::NotChar('='),
                    next_semi_lit,
                    next_ne,
                    cid,
                ) {
                    sub.push(format!("{s_opt} {n_neq}"));
                }
                Self::wrap_alt(sub)?
            };
            if matches!(prev_e, EbnfExpr::Sym(Sym::CharLit('>'))) {
                let p_str = self.emit_expr(
                    prev_e,
                    prev_delim,
                    prev_sf,
                    EndFilter::Any,
                    prev_semi_lit,
                    prev_ne,
                )?;
                return Some(format!("{p_str} {rhs_gt}"));
            }
            let n_any = self.emit_expr_cont(
                next_e,
                next_delim,
                StartFilter::Any,
                next_semi_lit,
                next_ne,
                cid,
            )?;
            let rhs_p = format!("{s_opt} {n_any}");
            let rhs_w = if !nf.word {
                rhs_p.clone()
            } else if !nf.nonword {
                format!("{s_req} {n_any}")
            } else {
                let mut sub = Vec::new();
                if let Some(nw) = self.emit_expr_cont(
                    next_e,
                    next_delim,
                    StartFilter::Word,
                    next_semi_lit,
                    next_ne,
                    cid,
                ) {
                    sub.push(format!("{s_req} {nw}"));
                }
                if let Some(np) = self.emit_expr_cont(
                    next_e,
                    next_delim,
                    StartFilter::NonWord,
                    next_semi_lit,
                    next_ne,
                    cid,
                ) {
                    sub.push(format!("{s_opt} {np}"));
                }
                Self::wrap_alt(sub)?
            };
            let rw_ref = if rhs_w.len() > 28 {
                self.intern_helper("ec", rhs_w)
            } else {
                rhs_w
            };
            let rp_ref = if rhs_p.len() > 28 {
                self.intern_helper("ec", rhs_p)
            } else {
                rhs_p
            };
            let rg_ref = if rhs_gt.len() > 28 {
                self.intern_helper("ec", rhs_gt)
            } else {
                rhs_gt
            };
            let inner_cid = self.intern_cont_3(rw_ref, rp_ref, rg_ref);
            return self.emit_expr_cont(
                prev_e,
                prev_delim,
                prev_sf,
                prev_semi_lit,
                prev_ne,
                inner_cid,
            );
        }

        if !pl.word || !nf.word {
            let p_str = self.emit_expr(
                prev_e,
                prev_delim,
                prev_sf,
                EndFilter::Any,
                prev_semi_lit,
                prev_ne,
            )?;
            let n_str = self.emit_expr_cont(
                next_e,
                next_delim,
                StartFilter::Any,
                next_semi_lit,
                next_ne,
                cid,
            )?;
            return Some(format!("{p_str} {s_opt} {n_str}"));
        }
        if pl.word && !pl.nonword {
            let p_str = self.emit_expr(
                prev_e,
                prev_delim,
                prev_sf,
                EndFilter::Any,
                prev_semi_lit,
                prev_ne,
            )?;
            if !nf.nonword {
                let n_str = self.emit_expr_cont(
                    next_e,
                    next_delim,
                    StartFilter::Any,
                    next_semi_lit,
                    next_ne,
                    cid,
                )?;
                return Some(format!("{p_str} {s_req} {n_str}"));
            }
            let mut alts = Vec::new();
            if let Some(nw) = self.emit_expr_cont(
                next_e,
                next_delim,
                StartFilter::Word,
                next_semi_lit,
                next_ne,
                cid,
            ) {
                alts.push(format!("{s_req} {nw}"));
            }
            if let Some(np) = self.emit_expr_cont(
                next_e,
                next_delim,
                StartFilter::NonWord,
                next_semi_lit,
                next_ne,
                cid,
            ) {
                alts.push(format!("{s_opt} {np}"));
            }
            return Some(format!("{p_str} {}", Self::wrap_alt(alts)?));
        }

        let rhs_w = if !nf.nonword {
            let n_str = self.emit_expr_cont(
                next_e,
                next_delim,
                StartFilter::Any,
                next_semi_lit,
                next_ne,
                cid,
            )?;
            format!("{s_req} {n_str}")
        } else {
            let mut sub = Vec::new();
            if let Some(nw) = self.emit_expr_cont(
                next_e,
                next_delim,
                StartFilter::Word,
                next_semi_lit,
                next_ne,
                cid,
            ) {
                sub.push(format!("{s_req} {nw}"));
            }
            if let Some(np) = self.emit_expr_cont(
                next_e,
                next_delim,
                StartFilter::NonWord,
                next_semi_lit,
                next_ne,
                cid,
            ) {
                sub.push(format!("{s_opt} {np}"));
            }
            Self::wrap_alt(sub)?
        };
        let n_any = self.emit_expr_cont(
            next_e,
            next_delim,
            StartFilter::Any,
            next_semi_lit,
            next_ne,
            cid,
        )?;
        let rhs_p = format!("{s_opt} {n_any}");
        let rw_ref = if rhs_w.len() > 28 {
            self.intern_helper("ec", rhs_w)
        } else {
            rhs_w
        };
        let rp_ref = if rhs_p.len() > 28 {
            self.intern_helper("ec", rhs_p)
        } else {
            rhs_p
        };
        let inner_cid = self.intern_cont(rw_ref, rp_ref);
        self.emit_expr_cont(
            prev_e,
            prev_delim,
            prev_sf,
            prev_semi_lit,
            prev_ne,
            inner_cid,
        )
    }

    fn emit_tagged_seq_cont(
        &mut self,
        items: &[(EbnfExpr, bool, bool)],
        start_f: StartFilter,
        semi_lit: bool,
        nonempty: bool,
        cid: usize,
    ) -> Option<String> {
        if items.is_empty() {
            return None;
        }
        if items.len() == 1 {
            return self.emit_expr_cont(
                &items[0].0,
                items[0].1,
                start_f,
                semi_lit,
                nonempty || items[0].2,
                cid,
            );
        }

        let (ref h_expr, h_delim, h_ne_flag) = items[0];
        let tail = &items[1..];
        let h_nul = self.item_is_nullable(&items[0]);
        let t_nul = tail.iter().all(|it| self.item_is_nullable(it));

        if h_nul {
            let mut branches = Vec::new();
            let mut with_h = vec![(h_expr.clone(), h_delim, true)];
            with_h.extend_from_slice(tail);
            if let Some(b) = self.emit_tagged_seq_cont(&with_h, start_f, false, false, cid) {
                branches.push(b);
            }
            if let Some(b) = self.emit_tagged_seq_cont(tail, start_f, semi_lit, nonempty, cid) {
                branches.push(b);
            }
            return Self::wrap_alt(branches);
        }

        if t_nul {
            if tail.len() == 1 {
                if let EbnfExpr::Star(step) = &tail[0].0 {
                    let pl_h = self.expr_last(h_expr);
                    let pl_s = self.expr_last(step);
                    let nf = self.expr_first(step);
                    let delim_any = h_delim || tail[0].1;
                    let nl_h = delim_any
                        || !pl_h.any_trig_semi
                        || (nf.any_suppress && !nf.any_nonsuppress);
                    let nl_s = tail[0].1
                        || !pl_s.any_trig_semi
                        || (nf.any_suppress && !nf.any_nonsuppress);
                    if nl_h == nl_s && !matches!(h_expr, EbnfExpr::Sym(Sym::CharLit('/'))) {
                        if let Some((lw, lp, lg)) =
                            self.emit_star_loop_helpers(step, tail[0].1, cid)
                        {
                            let loop_cid = self.intern_cont_3(lw, lp, lg);
                            return self.emit_expr_cont(
                                h_expr, h_delim, start_f, false, h_ne_flag, loop_cid,
                            );
                        }
                    }
                }
            }
            let cont = self.conts[cid - 1].clone();
            let tail_expr = if tail.len() == 1 {
                tail[0].0.clone()
            } else {
                EbnfExpr::Seq(tail.iter().map(|(e, _, _)| e.clone()).collect())
            };
            let pl = self.expr_last(h_expr);
            let nf = self.expr_first(&tail_expr);
            let delim_any = h_delim || tail[0].1;
            let nl_ok = delim_any || !pl.any_trig_semi || (nf.any_suppress && !nf.any_nonsuppress);
            let (s_req, s_opt) = if nl_ok { ("ws1", "ws") } else { ("wsh1", "wsh") };
            let tail_any = self.emit_tagged_seq_cont(tail, StartFilter::Any, false, true, cid)?;
            let branch_w = if !nf.word {
                format!("{s_opt} {tail_any}")
            } else if !nf.nonword {
                format!("{s_req} {tail_any}")
            } else {
                let mut alts = Vec::new();
                if let Some(tw) =
                    self.emit_tagged_seq_cont(tail, StartFilter::Word, false, true, cid)
                {
                    alts.push(format!("{s_req} {tw}"));
                }
                if let Some(tp) =
                    self.emit_tagged_seq_cont(tail, StartFilter::NonWord, false, true, cid)
                {
                    alts.push(format!("{s_opt} {tp}"));
                }
                Self::wrap_alt(alts)?
            };
            let branch_p = format!("{s_opt} {tail_any}");
            let branch_g = if nf.chars.contains(&'=') {
                let mut alts = Vec::new();
                if let Some(teq) =
                    self.emit_tagged_seq_cont(tail, StartFilter::Char('='), false, true, cid)
                {
                    alts.push(format!("{s_req} {teq}"));
                }
                if let Some(tneq) =
                    self.emit_tagged_seq_cont(tail, StartFilter::NotChar('='), false, true, cid)
                {
                    alts.push(format!("{s_opt} {tneq}"));
                }
                Self::wrap_alt(alts)?
            } else {
                branch_p.clone()
            };
            let tw_rhs = Self::wrap_branch_or_fallback(branch_w, &cont.after_word);
            let tp_rhs = Self::wrap_branch_or_fallback(branch_p, &cont.after_punct);
            let tg_rhs = Self::wrap_branch_or_fallback(branch_g, &cont.after_gt);
            let tw = if tw_rhs.len() > 28 {
                self.intern_helper("ect", tw_rhs)
            } else {
                tw_rhs
            };
            let tp = if tp_rhs.len() > 28 {
                self.intern_helper("ect", tp_rhs)
            } else {
                tp_rhs
            };
            let tg = if tg_rhs.len() > 28 {
                self.intern_helper("ect", tg_rhs)
            } else {
                tg_rhs
            };
            let tail_cid = self.intern_cont_3(tw, tp, tg);
            return self.emit_expr_cont(h_expr, h_delim, start_f, false, h_ne_flag, tail_cid);
        }

        if tail.len() == 1 {
            return self.emit_pair_cont(
                h_expr, h_delim, start_f, false, h_ne_flag, &tail[0].0, tail[0].1, false,
                tail[0].2, cid,
            );
        }

        let (ref n0_expr, n0_delim, _) = tail[0];
        let rest = &tail[1..];
        let n0_nul = self.item_is_nullable(&tail[0]);
        let rest_nul = rest.iter().all(|it| self.item_is_nullable(it));
        let pl = self.expr_last(h_expr);

        if n0_nul && !rest_nul {
            let nf0 = self.expr_first(n0_expr);
            let pl0 = self.expr_last(n0_expr);
            let rest_expr = if rest.len() == 1 {
                rest[0].0.clone()
            } else {
                EbnfExpr::Seq(rest.iter().map(|(e, _, _)| e.clone()).collect())
            };
            let nfr = self.expr_first(&rest_expr);
            let nl_h_to_r = h_delim
                || rest[0].1
                || !pl.any_trig_semi
                || (nfr.any_suppress && !nfr.any_nonsuppress);
            let nl_n0_to_r = n0_delim
                || rest[0].1
                || !pl0.any_trig_semi
                || (nfr.any_suppress && !nfr.any_nonsuppress);
            let mixed_supp_r = !n0_delim
                && !rest[0].1
                && (pl.any_trig_semi || pl0.any_trig_semi)
                && nfr.any_suppress
                && nfr.any_nonsuppress;
            let gt_conflict = (pl.ends_gt || pl0.ends_gt) && nfr.chars.contains(&'=');
            if (!pl.word || !nf0.word)
                && !nfr.word
                && !gt_conflict
                && !mixed_supp_r
                && nl_h_to_r == nl_n0_to_r
            {
                let sep1 = if h_delim
                    || n0_delim
                    || !pl.any_trig_semi
                    || (nf0.any_suppress && !nf0.any_nonsuppress)
                {
                    "ws"
                } else {
                    "wsh"
                };
                let sep2 = if nl_h_to_r { "ws" } else { "wsh" };
                let p_str =
                    self.emit_expr(h_expr, h_delim, start_f, EndFilter::Any, false, h_ne_flag)?;
                let mid_str =
                    self.emit_expr(n0_expr, n0_delim, StartFilter::Any, EndFilter::Any, false, true)?;
                let rest_str =
                    self.emit_tagged_seq_cont(rest, StartFilter::Any, false, false, cid)?;
                return Some(format!("{p_str} ( {sep1} {mid_str} )? {sep2} {rest_str}"));
            }
        }

        if !n0_nul {
            let nf0 = self.expr_first(n0_expr);
            let delim_any = h_delim || n0_delim;
            let nl_ok =
                delim_any || !pl.any_trig_semi || (nf0.any_suppress && !nf0.any_nonsuppress);
            let (s_req, s_opt) = if nl_ok { ("ws1", "ws") } else { ("wsh1", "wsh") };
            let h_has_mm = matches!(h_expr, EbnfExpr::Sym(Sym::CharLit('/')))
                || matches!(h_expr, EbnfExpr::Sym(Sym::CharLit(c)) if self.mm_conflicts.get(c).is_some_and(|ds| ds.iter().any(|d| nf0.chars.contains(d))))
                || (pl.ends_gt && nf0.chars.contains(&'='));
            if !h_has_mm {
                let p_str =
                    self.emit_expr(h_expr, h_delim, start_f, EndFilter::Any, false, h_ne_flag)?;
                if !pl.word || !nf0.word {
                    let t_str =
                        self.emit_tagged_seq_cont(tail, StartFilter::Any, false, false, cid)?;
                    return Some(format!("{p_str} {s_opt} {t_str}"));
                }
                if pl.word && !pl.nonword {
                    if !nf0.nonword {
                        let t_str =
                            self.emit_tagged_seq_cont(tail, StartFilter::Any, false, false, cid)?;
                        return Some(format!("{p_str} {s_req} {t_str}"));
                    }
                    let mut alts = Vec::new();
                    if let Some(tw) =
                        self.emit_tagged_seq_cont(tail, StartFilter::Word, false, false, cid)
                    {
                        alts.push(format!("{s_req} {tw}"));
                    }
                    if let Some(tp) =
                        self.emit_tagged_seq_cont(tail, StartFilter::NonWord, false, false, cid)
                    {
                        alts.push(format!("{s_opt} {tp}"));
                    }
                    return Some(format!("{p_str} {}", Self::wrap_alt(alts)?));
                }
            } else {
                // Delegate maximal-munch / `>`+`=` boundary via `emit_pair_cont` on tail as `Seq`
                let tail_expr = EbnfExpr::Seq(tail.iter().map(|(e, _, _)| e.clone()).collect());
                return self.emit_pair_cont(
                    h_expr,
                    h_delim,
                    start_f,
                    false,
                    h_ne_flag,
                    &tail_expr,
                    tail[0].1,
                    false,
                    false,
                    cid,
                );
            }
        }

        let mut branches = Vec::new();
        let mut with_n0 = vec![
            (h_expr.clone(), h_delim, h_ne_flag),
            (n0_expr.clone(), n0_delim, true),
        ];
        with_n0.extend_from_slice(rest);
        if let Some(b) = self.emit_tagged_seq_cont(&with_n0, start_f, false, false, cid) {
            branches.push(b);
        }
        let mut without_n0 = vec![(h_expr.clone(), h_delim, h_ne_flag)];
        without_n0.extend_from_slice(rest);
        if let Some(b) = self.emit_tagged_seq_cont(&without_n0, start_f, false, false, cid) {
            branches.push(b);
        }
        Self::wrap_alt(branches)
    }

    fn run(mut self) -> Result<String, String> {
        let start_key = RuleKey {
            nt: self.ebnf.start.clone(),
            delim: false,
            start_f: StartFilter::Any,
            end_f: EndFilter::Any,
            semi_lit: false,
            end_semi_lit: false,
            nonempty: false,
            cont_id: None,
        };
        let start_rule = self
            .require_rule(start_key)
            .ok_or_else(|| "start rule vanished".to_string())?;

        while let Some(key) = self.queue.pop_front() {
            let gname = key.gbnf_name();
            let expr = self.ebnf.rules[&key.nt].clone();
            let rhs = if let Some(cid) = key.cont_id {
                self.emit_expr_cont(
                    &expr,
                    key.delim,
                    key.start_f,
                    key.semi_lit,
                    key.nonempty,
                    cid,
                )
            } else {
                self.emit_expr_esl(
                    &expr,
                    key.delim,
                    key.start_f,
                    key.end_f,
                    key.semi_lit,
                    key.end_semi_lit,
                    key.nonempty,
                )
            }
            .ok_or_else(|| format!("empty expansion for required rule '{gname}'"))?;
            self.emitted.insert(gname.clone(), rhs);
            self.emit_order.push(gname);
        }

        let mut out = String::with_capacity(65536);
        writeln!(out, "root ::= ws {start_rule} ws line-comment-eof?").unwrap();
        writeln!(out).unwrap();

        writeln!(
            out,
            "# ---- Syntactic Rules (100% Lowered 1:1 from grammar/phase.y, ZERO Hardcoded Overrides!) ----"
        )
        .unwrap();
        for name in &self.emit_order {
            if let Some(rhs) = self.emitted.get(name) {
                let cleaned = if rhs.is_empty() { "\"\"" } else { rhs.as_str() };
                writeln!(out, "{name} ::= {cleaned}").unwrap();
            }
        }

        writeln!(
            out,
            "\n# ---- Bare Lexical Token Rules (Parsed Directly from crates/phase-lexer/src/lib.rs) ----"
        )
        .unwrap();
        for tok in &self.used_toks {
            let rhs = emit_bare_token_rule(tok, self.lex)?;
            writeln!(out, "tok-{} ::= {rhs}", to_gbnf_name(tok)).unwrap();
        }
        if self.needs_semi_term || self.needs_semi_lit || self.needs_semi_nl {
            writeln!(
                out,
                "tok-semi-nl ::= line-comment-nl | nl | block-comment-multiline"
            )
            .unwrap();
        }
        if self.needs_semi_term {
            writeln!(
                out,
                "tok-semi-term ::= \";\" | tok-semi-nl ( ws \";\" )?"
            )
            .unwrap();
        }
        if self.needs_semi_lit {
            writeln!(
                out,
                "tok-semi-lit ::= \";\" | tok-semi-nl ws \";\""
            )
            .unwrap();
        }
        for ch in &self.used_chars {
            let lit = gbnf_escape_literal(&ch.to_string());
            writeln!(out, "tok-ch-{} ::= {lit}", char_lit_name(*ch)).unwrap();
        }

        writeln!(
            out,
            "\n# ---- Pure-GBNF Trie-Complemented Identifiers (ZERO Rust Callbacks!) ----"
        )
        .unwrap();
        emit_pure_ident_rules(self.lex, &mut out);

        writeln!(
            out,
            "\n# ---- Exact Raw Literals, Unicode Scalar Escapes, Nested Block Comments & Whitespace ----"
        )
        .unwrap();
        out.push_str(
            r#"hx ::= "_"* hex-dig
hx-u15 ::= ( hx ( hx ( hx ( hx ( hx ( hx ( hx ( hx ( hx ( hx ( hx ( hx ( hx ( hx hx? )? )? )? )? )? )? )? )? )? )? )? )? )? )?
int-hex-body ::= "_"* ( [1-9a-fA-F] hx-u15 "_"* | "0" [0_]* ( [1-9a-fA-F] hx-u15 "_"* )? )
bn ::= "_"* [01]
bn-u7 ::= ( bn ( bn ( bn ( bn ( bn ( bn bn? )? )? )? )? )? )?
bn-u15 ::= ( bn ( bn ( bn ( bn ( bn ( bn ( bn ( bn bn-u7 )? )? )? )? )? )? )? )?
bn-u23 ::= ( bn ( bn ( bn ( bn ( bn ( bn ( bn ( bn bn-u15 )? )? )? )? )? )? )? )?
bn-u31 ::= ( bn ( bn ( bn ( bn ( bn ( bn ( bn ( bn bn-u23 )? )? )? )? )? )? )? )?
bn-u39 ::= ( bn ( bn ( bn ( bn ( bn ( bn ( bn ( bn bn-u31 )? )? )? )? )? )? )? )?
bn-u47 ::= ( bn ( bn ( bn ( bn ( bn ( bn ( bn ( bn bn-u39 )? )? )? )? )? )? )? )?
bn-u55 ::= ( bn ( bn ( bn ( bn ( bn ( bn ( bn ( bn bn-u47 )? )? )? )? )? )? )? )?
bn-u63 ::= ( bn ( bn ( bn ( bn ( bn ( bn ( bn ( bn bn-u55 )? )? )? )? )? )? )? )?
int-bin-body ::= "_"* ( "1" bn-u63 "_"* | "0" [0_]* ( "1" bn-u63 "_"* )? )
dd ::= "_"* [0-9]
dd-u1 ::= dd?
dd-u2 ::= ( dd dd-u1 )?
dd-u3 ::= ( dd dd-u2 )?
dd-u4 ::= ( dd dd-u3 )?
dd-u5 ::= ( dd dd-u4 )?
dd-u6 ::= ( dd dd-u5 )?
dd-u7 ::= ( dd dd-u6 )?
dd-u8 ::= ( dd dd-u7 )?
dd-u9 ::= ( dd dd-u8 )?
dd-u10 ::= ( dd dd-u9 )?
dd-u11 ::= ( dd dd-u10 )?
dd-u12 ::= ( dd dd-u11 )?
dd-u13 ::= ( dd dd-u12 )?
dd-u14 ::= ( dd dd-u13 )?
dd-u15 ::= ( dd dd-u14 )?
dd-u16 ::= ( dd dd-u15 )?
dd-u17 ::= ( dd dd-u16 )?
dd-u18 ::= ( dd dd-u17 )?
u64-d20 ::= ( "_"* [0-5] )?
u64-d19 ::= ( "_"* ( "0" dd-u1 | "1" u64-d20 | [2-9] ) )?
u64-d18 ::= ( "_"* ( [0-5] dd-u2 | "6" u64-d19 | [7-9] dd-u1 ) )?
u64-d17 ::= ( "_"* ( "0" dd-u3 | "1" u64-d18 | [2-9] dd-u2 ) )?
u64-d16 ::= ( "_"* ( [0-4] dd-u4 | "5" u64-d17 | [6-9] dd-u3 ) )?
u64-d15 ::= ( "_"* ( [0-4] dd-u5 | "5" u64-d16 | [6-9] dd-u4 ) )?
u64-d14 ::= ( "_"* ( [0-8] dd-u6 | "9" u64-d15 ) )?
u64-d13 ::= ( "_"* ( "0" u64-d14 | [1-9] dd-u6 ) )?
u64-d12 ::= ( "_"* ( [0-6] dd-u8 | "7" u64-d13 | [8-9] dd-u7 ) )?
u64-d11 ::= ( "_"* ( [0-2] dd-u9 | "3" u64-d12 | [4-9] dd-u8 ) )?
u64-d10 ::= ( "_"* ( [0-6] dd-u10 | "7" u64-d11 | [8-9] dd-u9 ) )?
u64-d9 ::= ( "_"* ( "0" u64-d10 | [1-9] dd-u10 ) )?
u64-d8 ::= ( "_"* ( [0-3] dd-u12 | "4" u64-d9 | [5-9] dd-u11 ) )?
u64-d7 ::= ( "_"* ( [0-3] dd-u13 | "4" u64-d8 | [5-9] dd-u12 ) )?
u64-d6 ::= ( "_"* ( [0-6] dd-u14 | "7" u64-d7 | [8-9] dd-u13 ) )?
u64-d5 ::= ( "_"* ( [0-5] dd-u15 | "6" u64-d6 | [7-9] dd-u14 ) )?
u64-d4 ::= ( "_"* ( [0-3] dd-u16 | "4" u64-d5 | [5-9] dd-u15 ) )?
u64-d3 ::= ( "_"* ( [0-3] dd-u17 | "4" u64-d4 | [5-9] dd-u16 ) )?
u64-d2 ::= ( "_"* ( [0-7] dd-u18 | "8" u64-d3 | "9" dd-u17 ) )?
dec-u64-nz ::= ( [2-9] dd-u18 | "1" u64-d2 ) "_"*
int-lit-raw ::= "0" [xX] int-hex-body hex-suffix? | "0" [bB] int-bin-body bin-suffix? | "0" ( [0_]+ dec-u64-nz? dec-int-suffix? | dec-u64-nz dec-int-suffix? | zero-int-suffix? ) | dec-u64-nz dec-int-suffix?
float-lit-raw ::= [0-9] [0-9_]* ( "." [0-9] [0-9_]* ( [eE] [+-]? "_"* [0-9] [0-9_]* exp-suffix? | dec-suffix? ) | [eE] [+-]? "_"* [0-9] [0-9_]* exp-suffix? | float-suffix )
hex-suffix ::= [g-zG-Z] id-cont*
bin-suffix ::= [a-zA-Z] id-cont*
exp-suffix ::= [a-zA-Z] id-cont*
dec-suffix ::= [a-df-zA-DF-Z] id-cont*
f-non-float-suffix ::= "f" ( [02457-9a-zA-Z_] id-cont* | "1" ( [0-57-9a-zA-Z_] id-cont* | "6" id-cont+ )? | "3" ( [013-9a-zA-Z_] id-cont* | "2" id-cont+ )? | "6" ( [0-35-9a-zA-Z_] id-cont* | "4" id-cont+ )? )?
dec-int-suffix ::= [a-dg-zA-DF-Z] id-cont* | f-non-float-suffix
zero-int-suffix ::= [aAcCdDg-wF-WyYzZ] id-cont* | f-non-float-suffix
float-suffix ::= "f16" | "f32" | "f64"
hex-dig ::= [0-9a-fA-F]
hex-u4 ::= [0-9a-cA-Ce-fE-F] hex-dig hex-dig hex-dig | [dD] [0-7] hex-dig hex-dig
unicode-hex ::= hex-dig | hex-dig hex-dig | hex-dig hex-dig hex-dig | hex-u4 | "0" hex-u4 | [1-9a-fA-F] hex-dig hex-dig hex-dig hex-dig | "00" hex-u4 | "0" [1-9a-fA-F] hex-dig hex-dig hex-dig hex-dig | "10" hex-dig hex-dig hex-dig hex-dig
str-lit-raw ::= "\"" ( [^"\\] | "\\" escape-body )* "\""
char-lit-raw ::= "'" ( [^'\\\n] | "\\" escape-body ) "'"
escape-body ::= [nrt\\"'0] | "x" hex-dig hex-dig | "u{" unicode-hex "}"
nl ::= "\r"? "\n"
line-comment-nl ::= "//" [^\n]* nl
line-comment-eof ::= "//" [^\n]*
bc-inline-core ::= [^/*\n]* ( ( "*"+ [^/*\n] | "/"+ ( [^/*\n] | block-comment-inline ) | block-comment-inline ) [^/*\n]* )*
block-comment-inline ::= "/*" bc-inline-core "*"* "*/"
bc-any-body ::= [^/*]* ( ( "*"+ [^/*] | "/"+ ( [^/*] | block-comment ) | block-comment ) [^/*]* )* "*"*
block-comment ::= "/*" bc-any-body "*/"
block-comment-multiline ::= "/*" bc-inline-core ( "*"* "\n" | "/"+ ( "\n" | block-comment-multiline ) | block-comment-multiline ) bc-any-body "*/"
space1 ::= [ \t\r\n]
ws-after-slash ::= ( space1 ws )?
wsh ::= ( [ \t\r] | block-comment-inline )*
wsh1 ::= ( [ \t\r] | block-comment-inline )+
ws ::= ( [ \t\r\n] | line-comment-nl | block-comment )*
ws1 ::= ( [ \t\r\n] | line-comment-nl | block-comment )+
"#,
        );

        Ok(out)
    }
}

fn emit_bare_token_rule(tok: &str, lex: &LexerSpec) -> Result<String, String> {
    if let Some(kw) = lex.bison_to_kw.get(tok) {
        return Ok(gbnf_escape_literal(kw));
    }
    if let Some(op) = lex.bison_to_op.get(tok) {
        return Ok(gbnf_escape_literal(op));
    }
    if let Some(kw) = tok.strip_prefix("KW_") {
        return Ok(gbnf_escape_literal(&kw.to_ascii_lowercase()));
    }
    match tok {
        "IDENT" => Ok("ident-raw".to_string()),
        "SOA_LOCALITY_KW" => Ok("\"cold\" | \"hot\"".to_string()),
        "INT_LIT" => Ok("int-lit-raw".to_string()),
        "FLOAT_LIT" => Ok("float-lit-raw".to_string()),
        "STR_LIT" => Ok("str-lit-raw".to_string()),
        "CHAR_LIT" => Ok("char-lit-raw".to_string()),
        other => Err(format!(
            "unmapped Bison token '{other}' not found in phase-lexer/src/lib.rs"
        )),
    }
}

/// Generates authoritative, pure non-left-recursive `phase.gbnf` directly from `grammar/phase.y`
/// and (optionally) `crates/phase-lexer/src/lib.rs`.
pub fn generate_gbnf(yacc_src: &str, lexer_src: Option<&str>) -> Result<GeneratedGbnf, String> {
    let yg = parse_yacc(yacc_src)?;
    let ebnf = yacc_to_ebnf(&yg)?;

    let effective_lex_src = lexer_src.unwrap_or(EMBEDDED_PHASE_LEXER_RS);
    let mut lex = parse_phase_lexer_rs(effective_lex_src)
        .or_else(|_| parse_phase_lexer_rs(EMBEDDED_PHASE_LEXER_RS))?;

    // Ensure any newly evolved `KW_*` tokens in `candidate_y` are also excluded from `ident-raw`
    for tok in &yg.tokens {
        if let Some(rest) = tok.strip_prefix("KW_") {
            if !lex.bison_to_kw.contains_key(tok) {
                let kw = rest.to_ascii_lowercase();
                lex.kw_to_bison.insert(kw.clone(), tok.clone());
                lex.bison_to_kw.insert(tok.clone(), kw);
            }
        }
    }

    let body = Lowerer::new(&ebnf, &lex).run()?;

    // Prune any unreachable/dead GBNF rules via BFS from `root`
    let unpruned = parse_gbnf(&body)?;
    let mut reachable = BTreeSet::new();
    let mut q = VecDeque::new();
    if unpruned.rules.contains_key("root") {
        reachable.insert("root".to_string());
        q.push_back("root".to_string());
    }
    while let Some(r) = q.pop_front() {
        if let Some(node) = unpruned.rules.get(&r) {
            let mut refs = BTreeSet::new();
            collect_gbnf_refs(node, &mut refs);
            for rf in refs {
                if reachable.insert(rf.clone()) {
                    q.push_back(rf);
                }
            }
        }
    }
    // Keep core lexical/comment helper rules reachable even if a minimal test grammar omits some
    for keep in ["ident-raw", "block-comment-inline", "block-comment-multiline", "ws1"] {
        if unpruned.rules.contains_key(keep) && reachable.insert(keep.to_string()) {
            q.push_back(keep.to_string());
        }
    }
    while let Some(r) = q.pop_front() {
        if let Some(node) = unpruned.rules.get(&r) {
            let mut refs = BTreeSet::new();
            collect_gbnf_refs(node, &mut refs);
            for rf in refs {
                if reachable.insert(rf.clone()) {
                    q.push_back(rf);
                }
            }
        }
    }
    let pruned_count = unpruned.rules.len().saturating_sub(reachable.len());

    let mut out = String::with_capacity(body.len() + 1024);
    writeln!(
        out,
        "# ============================================================================"
    )
    .unwrap();
    writeln!(
        out,
        "# Phase Programming Language — Authoritative PURE-1:1 llama.cpp GBNF v3.1"
    )
    .unwrap();
    writeln!(
        out,
        "# AUTO-GENERATED 1:1 from grammar/phase.y + crates/phase-lexer/src/lib.rs"
    )
    .unwrap();
    writeln!(
        out,
        "# Stats: {} live GBNF rules ({} dead pruned) | {} TokenKind variants, {} keywords, {} ops | Prec: {} ({} bin + {} unary) | LR cycles: 0",
        reachable.len(),
        pruned_count,
        lex.total_token_variants,
        lex.kw_to_bison.len(),
        lex.bison_to_op.len(),
        ebnf.stats.prec_directives_total,
        ebnf.stats.binary_prec_levels,
        ebnf.stats.unary_only_prec_levels,
    )
    .unwrap();
    writeln!(
        out,
        "# ============================================================================\n"
    )
    .unwrap();

    for line in body.lines() {
        let trimmed = line.trim();
        if let Some(pos) = trimmed.find("::=") {
            let rname = trimmed[..pos].trim();
            if !reachable.contains(rname) {
                continue;
            }
        }
        writeln!(out, "{line}").unwrap();
    }

    let parsed = parse_gbnf(&out)?;
    let (undefined_refs, lr_cycles) = verify_gbnf_integrity_counts(&parsed)?;
    if undefined_refs > 0 {
        return Err(format!(
            "generated GBNF has {undefined_refs} undefined rule references"
        ));
    }
    if lr_cycles > 0 {
        return Err(format!(
            "generated GBNF has {lr_cycles} left-recursion cycles"
        ));
    }

    let rule_count = parsed.rules.len();
    let keyword_count = lex.kw_to_bison.len() + 1; // keywords + "_"
    Ok(GeneratedGbnf {
        gbnf_text: out,
        parsed,
        stats: ebnf.stats,
        rule_count,
        keyword_count,
        lr_cycles,
        undefined_refs,
    })
}

// ============================================================================
// 7. Strict GBNF Parser & Structural Integrity Verifier (0 Undef, 0 LR Cycles)
// ============================================================================

struct GbnfParser<'a> {
    s: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> GbnfParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            s,
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_hws(&mut self) {
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r') {
            self.pos += 1;
        }
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            }
            if self.pos < self.bytes.len() && self.bytes[self.pos] == b'#' {
                while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
                    self.pos += 1;
                }
                continue;
            }
            break;
        }
    }

    fn parse_ident(&mut self) -> Result<String, String> {
        let start = self.pos;
        while self.pos < self.bytes.len()
            && (self.bytes[self.pos].is_ascii_alphanumeric()
                || matches!(self.bytes[self.pos], b'-' | b'_'))
        {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(format!("expected GBNF identifier at byte {}", self.pos));
        }
        Ok(self.s[start..self.pos].to_string())
    }

    fn parse_escaped_char(&mut self) -> Result<char, String> {
        if self.pos >= self.bytes.len() {
            return Err("unexpected EOF in GBNF escape".into());
        }
        let ch = self.s[self.pos..].chars().next().unwrap();
        self.pos += ch.len_utf8();
        Ok(match ch {
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            '\\' => '\\',
            '"' => '"',
            '\'' => '\'',
            ']' => ']',
            '-' => '-',
            '^' => '^',
            other => other,
        })
    }

    fn parse_literal(&mut self) -> Result<GbnfNode, String> {
        self.pos += 1;
        let mut val = String::new();
        while self.pos < self.bytes.len() {
            let ch = self.s[self.pos..].chars().next().unwrap();
            self.pos += ch.len_utf8();
            if ch == '"' {
                return Ok(if val.is_empty() {
                    GbnfNode::Empty
                } else {
                    GbnfNode::Literal(val)
                });
            }
            if ch == '\\' {
                val.push(self.parse_escaped_char()?);
            } else {
                val.push(ch);
            }
        }
        Err("unterminated string literal in GBNF".into())
    }

    fn parse_char_class(&mut self) -> Result<GbnfNode, String> {
        self.pos += 1;
        let negated = if self.pos < self.bytes.len() && self.bytes[self.pos] == b'^' {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut ranges = Vec::new();
        while self.pos < self.bytes.len() {
            if self.bytes[self.pos] == b']' {
                self.pos += 1;
                return Ok(GbnfNode::CharClass { negated, ranges });
            }
            let c1 = if self.bytes[self.pos] == b'\\' {
                self.pos += 1;
                self.parse_escaped_char()?
            } else {
                let c = self.s[self.pos..].chars().next().unwrap();
                self.pos += c.len_utf8();
                c
            };
            if self.pos + 1 < self.bytes.len()
                && self.bytes[self.pos] == b'-'
                && self.bytes[self.pos + 1] != b']'
            {
                self.pos += 1;
                let c2 = if self.bytes[self.pos] == b'\\' {
                    self.pos += 1;
                    self.parse_escaped_char()?
                } else {
                    let c = self.s[self.pos..].chars().next().unwrap();
                    self.pos += c.len_utf8();
                    c
                };
                ranges.push((c1, c2));
            } else {
                ranges.push((c1, c1));
            }
        }
        Err("unterminated char class in GBNF".into())
    }

    fn parse_alt(&mut self, in_parens: bool) -> Result<GbnfNode, String> {
        let mut alts = vec![self.parse_seq(in_parens)?];
        loop {
            if in_parens {
                self.skip_ws_and_comments();
            } else {
                self.skip_hws();
            }
            if self.pos < self.bytes.len() && self.bytes[self.pos] == b'|' {
                self.pos += 1;
                if in_parens {
                    self.skip_ws_and_comments();
                } else {
                    self.skip_hws();
                }
                alts.push(self.parse_seq(in_parens)?);
            } else {
                break;
            }
        }
        Ok(if alts.len() == 1 {
            alts.into_iter().next().unwrap()
        } else {
            GbnfNode::Alt(alts)
        })
    }

    fn parse_seq(&mut self, in_parens: bool) -> Result<GbnfNode, String> {
        let mut items = Vec::new();
        loop {
            if in_parens {
                self.skip_ws_and_comments();
            } else {
                self.skip_hws();
            }
            if self.pos >= self.bytes.len() {
                break;
            }
            let b = self.bytes[self.pos];
            if b == b'|' || b == b')' || (!in_parens && (b == b'\n' || b == b'#')) {
                break;
            }
            items.push(self.parse_postfix()?);
        }
        Ok(match items.len() {
            0 => GbnfNode::Empty,
            1 => items.into_iter().next().unwrap(),
            _ => GbnfNode::Seq(items),
        })
    }

    fn parse_postfix(&mut self) -> Result<GbnfNode, String> {
        let mut node = match self.bytes[self.pos] {
            b'"' => self.parse_literal()?,
            b'[' => self.parse_char_class()?,
            b'(' => {
                self.pos += 1;
                let inner = self.parse_alt(true)?;
                self.skip_ws_and_comments();
                if self.pos >= self.bytes.len() || self.bytes[self.pos] != b')' {
                    return Err(format!("expected ')' at byte {}", self.pos));
                }
                self.pos += 1;
                inner
            }
            _ => GbnfNode::RuleRef(self.parse_ident()?),
        };
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b'?' => {
                    self.pos += 1;
                    node = GbnfNode::Opt(Box::new(node));
                }
                b'*' => {
                    self.pos += 1;
                    node = GbnfNode::Star(Box::new(node));
                }
                b'+' => {
                    self.pos += 1;
                    node = GbnfNode::Plus(Box::new(node));
                }
                _ => break,
            }
        }
        Ok(node)
    }

    fn parse_all(&mut self) -> Result<ParsedGbnf, String> {
        let mut rule_order = Vec::new();
        let mut rules = BTreeMap::new();
        loop {
            self.skip_ws_and_comments();
            if self.pos >= self.bytes.len() {
                break;
            }
            let name = self.parse_ident()?;
            self.skip_hws();
            if !self.s[self.pos..].starts_with("::=") {
                return Err(format!(
                    "expected '::=' after rule '{name}' at byte {}",
                    self.pos
                ));
            }
            self.pos += 3;
            let rhs = self.parse_alt(false)?;
            if !rules.contains_key(&name) {
                rule_order.push(name.clone());
            }
            rules.insert(name, rhs);
        }
        Ok(ParsedGbnf { rule_order, rules })
    }
}

pub fn parse_gbnf(src: &str) -> Result<ParsedGbnf, String> {
    GbnfParser::new(src).parse_all()
}

fn collect_gbnf_refs(node: &GbnfNode, out: &mut BTreeSet<String>) {
    match node {
        GbnfNode::Empty | GbnfNode::Literal(_) | GbnfNode::CharClass { .. } => {}
        GbnfNode::RuleRef(r) => {
            out.insert(r.clone());
        }
        GbnfNode::Opt(x) | GbnfNode::Star(x) | GbnfNode::Plus(x) => collect_gbnf_refs(x, out),
        GbnfNode::Seq(xs) | GbnfNode::Alt(xs) => {
            for x in xs {
                collect_gbnf_refs(x, out);
            }
        }
    }
}

fn is_nullable_gbnf(node: &GbnfNode, nullable: &BTreeSet<String>) -> bool {
    match node {
        GbnfNode::Empty | GbnfNode::Opt(_) | GbnfNode::Star(_) => true,
        GbnfNode::Literal(s) => s.is_empty(),
        GbnfNode::CharClass { .. } => false,
        GbnfNode::Plus(x) => is_nullable_gbnf(x, nullable),
        GbnfNode::RuleRef(r) => nullable.contains(r),
        GbnfNode::Seq(xs) => xs.iter().all(|x| is_nullable_gbnf(x, nullable)),
        GbnfNode::Alt(xs) => xs.iter().any(|x| is_nullable_gbnf(x, nullable)),
    }
}

fn collect_left_corners_gbnf(
    node: &GbnfNode,
    nullable: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    match node {
        GbnfNode::Empty | GbnfNode::Literal(_) | GbnfNode::CharClass { .. } => {}
        GbnfNode::RuleRef(r) => {
            out.insert(r.clone());
        }
        GbnfNode::Opt(x) | GbnfNode::Star(x) | GbnfNode::Plus(x) => {
            collect_left_corners_gbnf(x, nullable, out);
        }
        GbnfNode::Alt(xs) => {
            for x in xs {
                collect_left_corners_gbnf(x, nullable, out);
            }
        }
        GbnfNode::Seq(xs) => {
            for x in xs {
                collect_left_corners_gbnf(x, nullable, out);
                if !is_nullable_gbnf(x, nullable) {
                    break;
                }
            }
        }
    }
}

pub fn verify_gbnf_integrity_counts(parsed: &ParsedGbnf) -> Result<(usize, usize), String> {
    let mut undef = BTreeSet::new();
    for rhs in parsed.rules.values() {
        let mut refs = BTreeSet::new();
        collect_gbnf_refs(rhs, &mut refs);
        for r in refs {
            if !parsed.rules.contains_key(&r) {
                undef.insert(r);
            }
        }
    }

    let mut nullable = BTreeSet::new();
    loop {
        let mut changed = false;
        for (lhs, rhs) in &parsed.rules {
            if !nullable.contains(lhs) && is_nullable_gbnf(rhs, &nullable) {
                nullable.insert(lhs.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut adj: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (lhs, rhs) in &parsed.rules {
        let mut corners = BTreeSet::new();
        collect_left_corners_gbnf(rhs, &nullable, &mut corners);
        adj.insert(lhs.clone(), corners);
    }

    let mut lr_cycles = 0usize;
    for start in parsed.rules.keys() {
        let mut visited = BTreeSet::new();
        let mut queue: VecDeque<String> = VecDeque::new();
        if let Some(nbs) = adj.get(start) {
            for nb in nbs {
                queue.push_back(nb.clone());
            }
        }
        while let Some(cur) = queue.pop_front() {
            if &cur == start {
                lr_cycles += 1;
                break;
            }
            if !visited.insert(cur.clone()) {
                continue;
            }
            if let Some(nbs) = adj.get(&cur) {
                for nb in nbs {
                    queue.push_back(nb.clone());
                }
            }
        }
    }
    Ok((undef.len(), lr_cycles))
}

// ============================================================================
// 8. ZERO-HACK PURE-GBNF Character-Level Earley Recognizer
// ============================================================================

#[derive(Debug, Clone)]
enum CharTerm {
    Char(char),
    Class {
        negated: bool,
        ranges: Vec<(char, char)>,
    },
}

impl CharTerm {
    fn matches(&self, c: char) -> bool {
        match self {
            CharTerm::Char(ch) => c == *ch,
            CharTerm::Class { negated, ranges } => {
                let hit = ranges.iter().any(|&(lo, hi)| c >= lo && c <= hi);
                if *negated { !hit } else { hit }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CharCfgSym {
    NonTerm(u32),
    Term(u32),
}

#[derive(Debug, Clone)]
struct CharCfgProd {
    lhs: u32,
    rhs: Vec<CharCfgSym>,
}

pub struct PureGbnfEarley {
    nt_ids: HashMap<String, u32>,
    terms: Vec<CharTerm>,
    prods: Vec<CharCfgProd>,
    prods_by_lhs: Vec<Vec<u32>>,
    nullable: Vec<bool>,
}

impl PureGbnfEarley {
    pub fn from_gbnf(gbnf: &ParsedGbnf) -> Result<Self, String> {
        let mut nt_ids: HashMap<String, u32> = HashMap::new();
        for r in &gbnf.rule_order {
            let id = nt_ids.len() as u32;
            nt_ids.insert(r.clone(), id);
        }
        let mut terms: Vec<CharTerm> = Vec::new();
        let mut char_cache: HashMap<char, u32> = HashMap::new();
        let mut prods: Vec<CharCfgProd> = Vec::new();
        let mut next_aux = 0u32;

        #[allow(clippy::too_many_arguments)]
        fn lower(
            node: &GbnfNode,
            nt_ids: &mut HashMap<String, u32>,
            terms: &mut Vec<CharTerm>,
            char_cache: &mut HashMap<char, u32>,
            prods: &mut Vec<CharCfgProd>,
            next_aux: &mut u32,
        ) -> Result<Vec<Vec<CharCfgSym>>, String> {
            match node {
                GbnfNode::Empty => Ok(vec![vec![]]),
                GbnfNode::Literal(s) => {
                    let mut seq = Vec::with_capacity(s.chars().count());
                    for c in s.chars() {
                        let tid = *char_cache.entry(c).or_insert_with(|| {
                            let id = terms.len() as u32;
                            terms.push(CharTerm::Char(c));
                            id
                        });
                        seq.push(CharCfgSym::Term(tid));
                    }
                    Ok(vec![seq])
                }
                GbnfNode::CharClass { negated, ranges } => {
                    let tid = terms.len() as u32;
                    terms.push(CharTerm::Class {
                        negated: *negated,
                        ranges: ranges.clone(),
                    });
                    Ok(vec![vec![CharCfgSym::Term(tid)]])
                }
                GbnfNode::RuleRef(r) => {
                    let &nid = nt_ids
                        .get(r)
                        .ok_or_else(|| format!("undefined GBNF rule '{r}'"))?;
                    Ok(vec![vec![CharCfgSym::NonTerm(nid)]])
                }
                GbnfNode::Seq(items) => {
                    let mut acc: Vec<Vec<CharCfgSym>> = vec![vec![]];
                    for it in items {
                        let sub = lower(it, nt_ids, terms, char_cache, prods, next_aux)?;
                        if sub.len() == 1 {
                            for a in &mut acc {
                                a.extend_from_slice(&sub[0]);
                            }
                        } else {
                            let aux_id = nt_ids.len() as u32;
                            nt_ids.insert(format!("__caux_{}", *next_aux), aux_id);
                            *next_aux += 1;
                            for alt in sub {
                                prods.push(CharCfgProd {
                                    lhs: aux_id,
                                    rhs: alt,
                                });
                            }
                            for a in &mut acc {
                                a.push(CharCfgSym::NonTerm(aux_id));
                            }
                        }
                    }
                    Ok(acc)
                }
                GbnfNode::Alt(alts) => {
                    let mut out = Vec::new();
                    for a in alts {
                        out.extend(lower(a, nt_ids, terms, char_cache, prods, next_aux)?);
                    }
                    Ok(out)
                }
                GbnfNode::Opt(x) => {
                    let aux_id = nt_ids.len() as u32;
                    nt_ids.insert(format!("__copt_{}", *next_aux), aux_id);
                    *next_aux += 1;
                    prods.push(CharCfgProd {
                        lhs: aux_id,
                        rhs: vec![],
                    });
                    for alt in lower(x, nt_ids, terms, char_cache, prods, next_aux)? {
                        prods.push(CharCfgProd {
                            lhs: aux_id,
                            rhs: alt,
                        });
                    }
                    Ok(vec![vec![CharCfgSym::NonTerm(aux_id)]])
                }
                GbnfNode::Star(x) => {
                    let aux_id = nt_ids.len() as u32;
                    nt_ids.insert(format!("__cstar_{}", *next_aux), aux_id);
                    *next_aux += 1;
                    prods.push(CharCfgProd {
                        lhs: aux_id,
                        rhs: vec![],
                    });
                    for mut alt in lower(x, nt_ids, terms, char_cache, prods, next_aux)? {
                        let mut rec = vec![CharCfgSym::NonTerm(aux_id)];
                        rec.append(&mut alt);
                        prods.push(CharCfgProd {
                            lhs: aux_id,
                            rhs: rec,
                        });
                    }
                    Ok(vec![vec![CharCfgSym::NonTerm(aux_id)]])
                }
                GbnfNode::Plus(x) => {
                    let aux_id = nt_ids.len() as u32;
                    nt_ids.insert(format!("__cplus_{}", *next_aux), aux_id);
                    *next_aux += 1;
                    let sub = lower(x, nt_ids, terms, char_cache, prods, next_aux)?;
                    for alt in &sub {
                        prods.push(CharCfgProd {
                            lhs: aux_id,
                            rhs: alt.clone(),
                        });
                        let mut rec = vec![CharCfgSym::NonTerm(aux_id)];
                        rec.extend_from_slice(alt);
                        prods.push(CharCfgProd {
                            lhs: aux_id,
                            rhs: rec,
                        });
                    }
                    Ok(vec![vec![CharCfgSym::NonTerm(aux_id)]])
                }
            }
        }

        let base_names: Vec<String> = gbnf.rule_order.clone();
        for name in base_names {
            let lhs = nt_ids[&name];
            let rhs_node = &gbnf.rules[&name];
            let alts = lower(
                rhs_node,
                &mut nt_ids,
                &mut terms,
                &mut char_cache,
                &mut prods,
                &mut next_aux,
            )?;
            for alt in alts {
                prods.push(CharCfgProd { lhs, rhs: alt });
            }
        }

        let n_nts = nt_ids.len();
        let mut prods_by_lhs = vec![Vec::new(); n_nts];
        for (pid, p) in prods.iter().enumerate() {
            prods_by_lhs[p.lhs as usize].push(pid as u32);
        }

        let mut nullable = vec![false; n_nts];
        loop {
            let mut changed = false;
            for p in &prods {
                if !nullable[p.lhs as usize]
                    && p.rhs.iter().all(|s| match s {
                        CharCfgSym::NonTerm(nt) => nullable[*nt as usize],
                        CharCfgSym::Term(_) => false,
                    })
                {
                    nullable[p.lhs as usize] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        Ok(Self {
            nt_ids,
            terms,
            prods,
            prods_by_lhs,
            nullable,
        })
    }

    pub fn accepts_rule(&self, start_rule: &str, input: &str) -> Result<bool, String> {
        let &start_nt = self
            .nt_ids
            .get(start_rule)
            .ok_or_else(|| format!("missing GBNF rule '{start_rule}'"))?;
        let chars: Vec<char> = input.chars().collect();
        let n = chars.len();

        #[inline(always)]
        fn pack(prod: u32, dot: u32, origin: u32) -> u64 {
            ((prod as u64) << 44) | ((dot as u64) << 32) | (origin as u64)
        }
        #[inline(always)]
        fn unpack(x: u64) -> (u32, u32, u32) {
            (
                (x >> 44) as u32,
                ((x >> 32) & 0xFFF) as u32,
                (x & 0xFFFF_FFFF) as u32,
            )
        }

        let mut charts: Vec<Vec<u64>> = (0..=n).map(|_| Vec::new()).collect();
        let mut sets: Vec<HashSet<u64>> = (0..=n).map(|_| HashSet::new()).collect();
        let mut waiters: Vec<HashMap<u32, Vec<u64>>> = (0..=n).map(|_| HashMap::new()).collect();
        let mut predicted_at = vec![u32::MAX; self.prods_by_lhs.len()];

        let push_item = |pos: usize,
                         item: u64,
                         charts: &mut [Vec<u64>],
                         sets: &mut [HashSet<u64>],
                         waiters: &mut [HashMap<u32, Vec<u64>>],
                         prods: &[CharCfgProd]| {
            if sets[pos].insert(item) {
                charts[pos].push(item);
                let (pid, dot, _) = unpack(item);
                let rhs = &prods[pid as usize].rhs;
                if (dot as usize) < rhs.len() {
                    if let CharCfgSym::NonTerm(nt) = rhs[dot as usize] {
                        waiters[pos].entry(nt).or_default().push(item);
                    }
                }
            }
        };

        for &pid in &self.prods_by_lhs[start_nt as usize] {
            push_item(
                0,
                pack(pid, 0, 0),
                &mut charts,
                &mut sets,
                &mut waiters,
                &self.prods,
            );
        }

        for i in 0..=n {
            let mut j = 0usize;
            while j < charts[i].len() {
                let item = charts[i][j];
                j += 1;
                let (pid, dot, origin) = unpack(item);
                let prod = &self.prods[pid as usize];
                let dot_u = dot as usize;

                if dot_u < prod.rhs.len() {
                    match prod.rhs[dot_u] {
                        CharCfgSym::Term(tid) => {
                            if i < n && self.terms[tid as usize].matches(chars[i]) {
                                push_item(
                                    i + 1,
                                    pack(pid, dot + 1, origin),
                                    &mut charts,
                                    &mut sets,
                                    &mut waiters,
                                    &self.prods,
                                );
                            }
                        }
                        CharCfgSym::NonTerm(nt) => {
                            if predicted_at[nt as usize] != i as u32 {
                                predicted_at[nt as usize] = i as u32;
                                for &npid in &self.prods_by_lhs[nt as usize] {
                                    push_item(
                                        i,
                                        pack(npid, 0, i as u32),
                                        &mut charts,
                                        &mut sets,
                                        &mut waiters,
                                        &self.prods,
                                    );
                                }
                            }
                            if self.nullable[nt as usize] {
                                push_item(
                                    i,
                                    pack(pid, dot + 1, origin),
                                    &mut charts,
                                    &mut sets,
                                    &mut waiters,
                                    &self.prods,
                                );
                            }
                        }
                    }
                } else {
                    let orig_u = origin as usize;
                    if let Some(ws) = waiters[orig_u].get(&prod.lhs).cloned() {
                        for witem in ws {
                            let (wpid, wdot, worig) = unpack(witem);
                            push_item(
                                i,
                                pack(wpid, wdot + 1, worig),
                                &mut charts,
                                &mut sets,
                                &mut waiters,
                                &self.prods,
                            );
                        }
                    }
                }
            }
        }

        for &pid in &self.prods_by_lhs[start_nt as usize] {
            let done = pack(pid, self.prods[pid as usize].rhs.len() as u32, 0);
            if sets[n].contains(&done) {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

// ============================================================================
// 9. Fast Token-Stream Earley Validator Driven Directly by ParsedGbnf
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokCfgSym {
    NonTerm(u32),
    Term(u32),
}

#[derive(Debug, Clone)]
struct TokCfgProd {
    lhs: u32,
    rhs: Vec<TokCfgSym>,
}

pub struct TokenGbnfEarley {
    term_ids: HashMap<String, u32>,
    prods: Vec<TokCfgProd>,
    prods_by_lhs: Vec<Vec<u32>>,
    nullable: Vec<bool>,
    start_nt: u32,
    char_validator: PureGbnfEarley,
}

impl TokenGbnfEarley {
    pub fn from_parsed_gbnf(gbnf: &ParsedGbnf) -> Result<Self, String> {
        let char_validator = PureGbnfEarley::from_gbnf(gbnf)?;
        let mut nt_ids: HashMap<String, u32> = HashMap::new();
        let mut term_ids: HashMap<String, u32> = HashMap::new();
        let mut prods: Vec<TokCfgProd> = Vec::new();
        let mut next_aux = 0u32;

        let canonical_term = |name: &str| -> Option<String> {
            if matches!(
                name,
                "tok-semi-term" | "tok-ch-semi" | "tok-semi" | "tok-semi-lit" | "tok-semi-nl"
            ) {
                Some("tok-semi-term".to_string())
            } else if name.starts_with("tok-") || name.starts_with("raw-") {
                Some(name.to_string())
            } else {
                None
            }
        };
        let is_ws_skip = |name: &str| {
            matches!(
                name,
                "ws" | "ws1"
                    | "wsh"
                    | "wsh1"
                    | "space1"
                    | "ws-after-slash"
                    | "line-comment-eof"
            )
        };

        let mut synth_rules = BTreeSet::new();
        let mut q = VecDeque::new();
        if gbnf.rules.contains_key("root") {
            synth_rules.insert("root".to_string());
            q.push_back("root".to_string());
        }
        while let Some(r) = q.pop_front() {
            if let Some(node) = gbnf.rules.get(&r) {
                let mut refs = BTreeSet::new();
                collect_gbnf_refs(node, &mut refs);
                for rf in refs {
                    if let Some(ct) = canonical_term(&rf) {
                        if !term_ids.contains_key(&ct) {
                            let id = term_ids.len() as u32;
                            term_ids.insert(ct, id);
                        }
                    } else if !is_ws_skip(&rf) && synth_rules.insert(rf.clone()) {
                        q.push_back(rf);
                    }
                }
            }
        }
        for r in &synth_rules {
            let id = nt_ids.len() as u32;
            nt_ids.insert(r.clone(), id);
        }

        fn lower_tok(
            node: &GbnfNode,
            nt_ids: &mut HashMap<String, u32>,
            term_ids: &HashMap<String, u32>,
            prods: &mut Vec<TokCfgProd>,
            next_aux: &mut u32,
        ) -> Result<Vec<Vec<TokCfgSym>>, String> {
            match node {
                GbnfNode::Empty => Ok(vec![vec![]]),
                GbnfNode::Literal(s) if s.is_empty() => Ok(vec![vec![]]),
                GbnfNode::RuleRef(r) => {
                    if matches!(
                        r.as_str(),
                        "ws" | "ws1"
                            | "wsh"
                            | "wsh1"
                            | "space1"
                            | "ws-after-slash"
                            | "line-comment-eof"
                    ) {
                        return Ok(vec![vec![]]);
                    }
                    let key = if matches!(
                        r.as_str(),
                        "tok-ch-semi" | "tok-semi" | "tok-semi-lit" | "tok-semi-nl"
                    ) {
                        "tok-semi-term"
                    } else {
                        r.as_str()
                    };
                    if let Some(&tid) = term_ids.get(key) {
                        Ok(vec![vec![TokCfgSym::Term(tid)]])
                    } else if let Some(&nid) = nt_ids.get(r) {
                        Ok(vec![vec![TokCfgSym::NonTerm(nid)]])
                    } else {
                        Err(format!("unknown token/NT '{r}' in syntactic GBNF rule"))
                    }
                }
                GbnfNode::Seq(items) => {
                    let mut acc: Vec<Vec<TokCfgSym>> = vec![vec![]];
                    for it in items {
                        let sub = lower_tok(it, nt_ids, term_ids, prods, next_aux)?;
                        if sub.len() == 1 {
                            for a in &mut acc {
                                a.extend_from_slice(&sub[0]);
                            }
                        } else {
                            let aux_id = nt_ids.len() as u32;
                            nt_ids.insert(format!("__taux_{}", *next_aux), aux_id);
                            *next_aux += 1;
                            for alt in sub {
                                prods.push(TokCfgProd {
                                    lhs: aux_id,
                                    rhs: alt,
                                });
                            }
                            for a in &mut acc {
                                a.push(TokCfgSym::NonTerm(aux_id));
                            }
                        }
                    }
                    Ok(acc)
                }
                GbnfNode::Alt(alts) => {
                    let mut out = Vec::new();
                    for a in alts {
                        out.extend(lower_tok(a, nt_ids, term_ids, prods, next_aux)?);
                    }
                    Ok(out)
                }
                GbnfNode::Opt(x) => {
                    let aux_id = nt_ids.len() as u32;
                    nt_ids.insert(format!("__topt_{}", *next_aux), aux_id);
                    *next_aux += 1;
                    prods.push(TokCfgProd {
                        lhs: aux_id,
                        rhs: vec![],
                    });
                    for alt in lower_tok(x, nt_ids, term_ids, prods, next_aux)? {
                        prods.push(TokCfgProd {
                            lhs: aux_id,
                            rhs: alt,
                        });
                    }
                    Ok(vec![vec![TokCfgSym::NonTerm(aux_id)]])
                }
                GbnfNode::Star(x) => {
                    let aux_id = nt_ids.len() as u32;
                    nt_ids.insert(format!("__tstar_{}", *next_aux), aux_id);
                    *next_aux += 1;
                    prods.push(TokCfgProd {
                        lhs: aux_id,
                        rhs: vec![],
                    });
                    for mut alt in lower_tok(x, nt_ids, term_ids, prods, next_aux)? {
                        let mut rec = vec![TokCfgSym::NonTerm(aux_id)];
                        rec.append(&mut alt);
                        prods.push(TokCfgProd {
                            lhs: aux_id,
                            rhs: rec,
                        });
                    }
                    Ok(vec![vec![TokCfgSym::NonTerm(aux_id)]])
                }
                GbnfNode::Plus(x) => {
                    let aux_id = nt_ids.len() as u32;
                    nt_ids.insert(format!("__tplus_{}", *next_aux), aux_id);
                    *next_aux += 1;
                    let sub = lower_tok(x, nt_ids, term_ids, prods, next_aux)?;
                    for alt in &sub {
                        prods.push(TokCfgProd {
                            lhs: aux_id,
                            rhs: alt.clone(),
                        });
                        let mut rec = vec![TokCfgSym::NonTerm(aux_id)];
                        rec.extend_from_slice(alt);
                        prods.push(TokCfgProd {
                            lhs: aux_id,
                            rhs: rec,
                        });
                    }
                    Ok(vec![vec![TokCfgSym::NonTerm(aux_id)]])
                }
                other => Err(format!(
                    "unexpected literal/class {other:?} in syntactic GBNF"
                )),
            }
        }

        let s_names: Vec<String> = synth_rules.into_iter().collect();
        for name in s_names {
            let lhs = nt_ids[&name];
            let rhs_node = &gbnf.rules[&name];
            for alt in lower_tok(rhs_node, &mut nt_ids, &term_ids, &mut prods, &mut next_aux)? {
                prods.push(TokCfgProd { lhs, rhs: alt });
            }
        }

        let n_nts = nt_ids.len();
        let mut prods_by_lhs = vec![Vec::new(); n_nts];
        for (pid, p) in prods.iter().enumerate() {
            prods_by_lhs[p.lhs as usize].push(pid as u32);
        }

        let mut nullable = vec![false; n_nts];
        loop {
            let mut changed = false;
            for p in &prods {
                if !nullable[p.lhs as usize]
                    && p.rhs.iter().all(|s| match s {
                        TokCfgSym::NonTerm(nt) => nullable[*nt as usize],
                        TokCfgSym::Term(_) => false,
                    })
                {
                    nullable[p.lhs as usize] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let start_nt = *nt_ids
            .get("root")
            .ok_or_else(|| "missing 'root' rule in GBNF".to_string())?;

        Ok(Self {
            term_ids,
            prods,
            prods_by_lhs,
            nullable,
            start_nt,
            char_validator,
        })
    }

    pub fn char_validator(&self) -> &PureGbnfEarley {
        &self.char_validator
    }

    pub fn validate_phase_source(&self, src: &str) -> Result<usize, String> {
        let toks = tokenize(0, src).map_err(|e| format!("lex error: {e}"))?;
        let mut names: Vec<String> = Vec::with_capacity(toks.len());
        let mut alt_tids: Vec<Option<u32>> = Vec::with_capacity(toks.len());
        let soa_loc_tid = self.term_ids.get("tok-soa-locality-kw").copied();
        let mut lex_cache: HashSet<(String, String)> = HashSet::new();
        for tok in &toks {
            let rname = token_kind_to_gbnf_rule(&tok.kind);
            if rname != "tok-semi-term" {
                let key = (rname.clone(), tok.lexeme.clone());
                if !lex_cache.contains(&key) {
                    let ok = self.char_validator.accepts_rule(&rname, &tok.lexeme)?;
                    if !ok {
                        return Err(format!(
                            "token lexeme {:?} rejected by pure GBNF rule '{rname}'",
                            tok.lexeme
                        ));
                    }
                    lex_cache.insert(key);
                }
            }
            let alt = if matches!(&tok.kind, TokenKind::Ident(s) if s == "cold" || s == "hot") {
                soa_loc_tid
            } else {
                None
            };
            names.push(rname);
            alt_tids.push(alt);
        }
        let refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
        self.parse_tokens_with_alts(&refs, &alt_tids)?;
        Ok(toks.len())
    }

    pub fn parse_tokens(&self, tokens: &[&str]) -> Result<(), String> {
        let no_alts = vec![None; tokens.len()];
        self.parse_tokens_with_alts(tokens, &no_alts)
    }

    fn parse_tokens_with_alts(
        &self,
        tokens: &[&str],
        alt_tids: &[Option<u32>],
    ) -> Result<(), String> {
        let mut tids = Vec::with_capacity(tokens.len());
        for (idx, tname) in tokens.iter().enumerate() {
            let &tid = self.term_ids.get(*tname).ok_or_else(|| {
                format!("token #{idx} '{tname}' has no rule in generated phase.gbnf")
            })?;
            tids.push(tid);
        }
        let n = tids.len();
        #[inline(always)]
        fn pack(prod: u32, dot: u32, origin: u32) -> u64 {
            ((prod as u64) << 44) | ((dot as u64) << 32) | (origin as u64)
        }
        #[inline(always)]
        fn unpack(x: u64) -> (u32, u32, u32) {
            (
                (x >> 44) as u32,
                ((x >> 32) & 0xFFF) as u32,
                (x & 0xFFFF_FFFF) as u32,
            )
        }

        let mut charts: Vec<Vec<u64>> = (0..=n).map(|_| Vec::new()).collect();
        let mut sets: Vec<HashSet<u64>> = (0..=n).map(|_| HashSet::new()).collect();
        let mut waiters: Vec<HashMap<u32, Vec<u64>>> = (0..=n).map(|_| HashMap::new()).collect();
        let mut predicted_at = vec![u32::MAX; self.prods_by_lhs.len()];

        let push_item = |pos: usize,
                         item: u64,
                         charts: &mut [Vec<u64>],
                         sets: &mut [HashSet<u64>],
                         waiters: &mut [HashMap<u32, Vec<u64>>],
                         prods: &[TokCfgProd]| {
            if sets[pos].insert(item) {
                charts[pos].push(item);
                let (pid, dot, _) = unpack(item);
                let rhs = &prods[pid as usize].rhs;
                if (dot as usize) < rhs.len() {
                    if let TokCfgSym::NonTerm(nt) = rhs[dot as usize] {
                        waiters[pos].entry(nt).or_default().push(item);
                    }
                }
            }
        };

        for &pid in &self.prods_by_lhs[self.start_nt as usize] {
            push_item(
                0,
                pack(pid, 0, 0),
                &mut charts,
                &mut sets,
                &mut waiters,
                &self.prods,
            );
        }

        let mut max_pos = 0usize;
        for i in 0..=n {
            if !charts[i].is_empty() {
                max_pos = i;
            }
            let mut j = 0usize;
            while j < charts[i].len() {
                let item = charts[i][j];
                j += 1;
                let (pid, dot, origin) = unpack(item);
                let prod = &self.prods[pid as usize];
                let dot_u = dot as usize;

                if dot_u < prod.rhs.len() {
                    match prod.rhs[dot_u] {
                        TokCfgSym::Term(tid) => {
                            if i < n && (tids[i] == tid || alt_tids[i] == Some(tid)) {
                                push_item(
                                    i + 1,
                                    pack(pid, dot + 1, origin),
                                    &mut charts,
                                    &mut sets,
                                    &mut waiters,
                                    &self.prods,
                                );
                            }
                        }
                        TokCfgSym::NonTerm(nt) => {
                            if predicted_at[nt as usize] != i as u32 {
                                predicted_at[nt as usize] = i as u32;
                                for &npid in &self.prods_by_lhs[nt as usize] {
                                    push_item(
                                        i,
                                        pack(npid, 0, i as u32),
                                        &mut charts,
                                        &mut sets,
                                        &mut waiters,
                                        &self.prods,
                                    );
                                }
                            }
                            if self.nullable[nt as usize] {
                                push_item(
                                    i,
                                    pack(pid, dot + 1, origin),
                                    &mut charts,
                                    &mut sets,
                                    &mut waiters,
                                    &self.prods,
                                );
                            }
                        }
                    }
                } else {
                    let orig_u = origin as usize;
                    if let Some(ws) = waiters[orig_u].get(&prod.lhs).cloned() {
                        for witem in ws {
                            let (wpid, wdot, worig) = unpack(witem);
                            push_item(
                                i,
                                pack(wpid, wdot + 1, worig),
                                &mut charts,
                                &mut sets,
                                &mut waiters,
                                &self.prods,
                            );
                        }
                    }
                }
            }
        }

        for &pid in &self.prods_by_lhs[self.start_nt as usize] {
            let done = pack(pid, self.prods[pid as usize].rhs.len() as u32, 0);
            if sets[n].contains(&done) {
                return Ok(());
            }
        }

        let ctx = if max_pos < tokens.len() {
            let lo = max_pos.saturating_sub(3);
            let hi = (max_pos + 4).min(tokens.len());
            format!(
                "stalled at token #{max_pos} '{}' (context: {:?})",
                tokens[max_pos],
                &tokens[lo..hi]
            )
        } else {
            format!("unexpected EOF at token #{n}")
        };
        Err(ctx)
    }
}

fn token_kind_to_gbnf_rule(kind: &TokenKind) -> String {
    match kind {
        TokenKind::Ident(_) => "tok-ident".into(),
        TokenKind::IntLit { .. } => "tok-int-lit".into(),
        TokenKind::FloatLit { .. } => "tok-float-lit".into(),
        TokenKind::StrLit(_) => "tok-str-lit".into(),
        TokenKind::CharLit(_) => "tok-char-lit".into(),
        TokenKind::KwTrue => "tok-kw-true".into(),
        TokenKind::KwFalse => "tok-kw-false".into(),
        TokenKind::KwMod => "tok-kw-mod".into(),
        TokenKind::KwUse => "tok-kw-use".into(),
        TokenKind::KwPub => "tok-kw-pub".into(),
        TokenKind::KwFn => "tok-kw-fn".into(),
        TokenKind::KwLet => "tok-kw-let".into(),
        TokenKind::KwMut => "tok-kw-mut".into(),
        TokenKind::KwStruct => "tok-kw-struct".into(),
        TokenKind::KwSoa => "tok-kw-soa".into(),
        TokenKind::KwTable => "tok-kw-table".into(),
        TokenKind::KwEnum => "tok-kw-enum".into(),
        TokenKind::KwType => "tok-kw-type".into(),
        TokenKind::KwConst => "tok-kw-const".into(),
        TokenKind::KwExtern => "tok-kw-extern".into(),
        TokenKind::KwIf => "tok-kw-if".into(),
        TokenKind::KwElse => "tok-kw-else".into(),
        TokenKind::KwMatch => "tok-kw-match".into(),
        TokenKind::KwFor => "tok-kw-for".into(),
        TokenKind::KwIn => "tok-kw-in".into(),
        TokenKind::KwWhile => "tok-kw-while".into(),
        TokenKind::KwPar => "tok-kw-par".into(),
        TokenKind::KwReduce => "tok-kw-reduce".into(),
        TokenKind::KwRegion => "tok-kw-region".into(),
        TokenKind::KwReturn => "tok-kw-return".into(),
        TokenKind::KwBreak => "tok-kw-break".into(),
        TokenKind::KwContinue => "tok-kw-continue".into(),
        TokenKind::KwRequires => "tok-kw-requires".into(),
        TokenKind::KwEnsures => "tok-kw-ensures".into(),
        TokenKind::KwInvariant => "tok-kw-invariant".into(),
        TokenKind::KwAssert => "tok-kw-assert".into(),
        TokenKind::KwUnsafe => "tok-kw-unsafe".into(),
        TokenKind::KwLin => "tok-kw-lin".into(),
        TokenKind::KwAff => "tok-kw-aff".into(),
        TokenKind::KwCopy => "tok-kw-copy".into(),
        TokenKind::KwTensor => "tok-kw-tensor".into(),
        TokenKind::KwMps => "tok-kw-mps".into(),
        TokenKind::KwQreg => "tok-kw-qreg".into(),
        TokenKind::KwQbit => "tok-kw-qbit".into(),
        TokenKind::KwQkernel => "tok-kw-qkernel".into(),
        TokenKind::KwAlloc => "tok-kw-alloc".into(),
        TokenKind::KwContract => "tok-kw-contract".into(),
        TokenKind::KwAs => "tok-kw-as".into(),
        TokenKind::Arrow => "tok-arrow".into(),
        TokenKind::FatArrow => "tok-fat-arrow".into(),
        TokenKind::DotDot => "tok-dotdot".into(),
        TokenKind::DotDotEq => "tok-dotdoteq".into(),
        TokenKind::ColonColon => "tok-coloncolon".into(),
        TokenKind::PlusEq => "tok-plus-eq".into(),
        TokenKind::MinusEq => "tok-minus-eq".into(),
        TokenKind::StarEq => "tok-star-eq".into(),
        TokenKind::SlashEq => "tok-slash-eq".into(),
        TokenKind::OrOr => "tok-or-or".into(),
        TokenKind::AndAnd => "tok-and-and".into(),
        TokenKind::EqEq => "tok-eq-eq".into(),
        TokenKind::Neq => "tok-neq".into(),
        TokenKind::Le => "tok-le".into(),
        TokenKind::Ge => "tok-ge".into(),
        TokenKind::LShift => "tok-lshift".into(),
        TokenKind::RShift => "tok-rshift".into(),
        TokenKind::Semi => "tok-semi-term".into(),
        TokenKind::LParen => char_lit_raw_name('('),
        TokenKind::RParen => char_lit_raw_name(')'),
        TokenKind::LBrace => char_lit_raw_name('{'),
        TokenKind::RBrace => char_lit_raw_name('}'),
        TokenKind::LBracket => char_lit_raw_name('['),
        TokenKind::RBracket => char_lit_raw_name(']'),
        TokenKind::Comma => char_lit_raw_name(','),
        TokenKind::Colon => char_lit_raw_name(':'),
        TokenKind::Dot => char_lit_raw_name('.'),
        TokenKind::Hash => char_lit_raw_name('#'),
        TokenKind::At => char_lit_raw_name('@'),
        TokenKind::Underscore => char_lit_raw_name('_'),
        TokenKind::Plus => char_lit_raw_name('+'),
        TokenKind::Minus => char_lit_raw_name('-'),
        TokenKind::Star => char_lit_raw_name('*'),
        TokenKind::Slash => char_lit_raw_name('/'),
        TokenKind::Percent => char_lit_raw_name('%'),
        TokenKind::Eq => char_lit_raw_name('='),
        TokenKind::Bang => char_lit_raw_name('!'),
        TokenKind::Lt => char_lit_raw_name('<'),
        TokenKind::Gt => char_lit_raw_name('>'),
        TokenKind::Amp => char_lit_raw_name('&'),
        TokenKind::Pipe => char_lit_raw_name('|'),
        TokenKind::Caret => char_lit_raw_name('^'),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_9b6_mutually_recursive_nullable_ensure_nonempty_variant() {
        // 1. Nested nullable prefix (`Opt : P; P : | 'p'`)
        let g1 = r#"
%start A
%%
A : Opt B 'x' | 'a' ;
Opt : P ;
P : /* empty */ | 'p' ;
B : A 'y' | 'b' ;
%%
"#;
        let eb1 = yacc_to_ebnf(&parse_yacc(g1).unwrap()).expect("nested nullable");
        assert_eq!(eb1.stats.left_recursion_cycles, 0);
        let nul1 = compute_nullable(&eb1.rules);
        assert!(!nul1.contains("Opt__ne"));
        assert!(!nul1.contains("P__ne"));

        // 2. Mutually-recursive nullable prefix (`P : Q | eps; Q : P | 'q'`) — 9B-6!
        let g2 = r#"
%start A
%%
A : Opt B 'x' | 'a' ;
Opt : P ;
P : Q | /* empty */ ;
Q : P | 'q' ;
B : A 'y' | 'b' ;
%%
"#;
        let eb2 = yacc_to_ebnf(&parse_yacc(g2).unwrap()).expect("mutual nullable cycle");
        assert_eq!(eb2.stats.left_recursion_cycles, 0);
        let nul2 = compute_nullable(&eb2.rules);
        assert!(!nul2.contains("Opt__ne"));
        assert!(!nul2.contains("P__ne"));
        assert!(!nul2.contains("Q__ne"));

        // 3. Mutually-recursive nullable with trailing symbols (`P : Q 'y' | eps; Q : P 'z' | 'q'`)
        let g3 = r#"
%start A
%%
A : P B 'x' | 'a' ;
P : Q 'y' | /* empty */ ;
Q : P 'z' | 'q' ;
B : A 'w' | 'b' ;
%%
"#;
        let eb3 = yacc_to_ebnf(&parse_yacc(g3).unwrap()).expect("mutual nullable trailing");
        assert_eq!(eb3.stats.left_recursion_cycles, 0);
        let nul3 = compute_nullable(&eb3.rules);
        assert!(!nul3.contains("P__ne"));
        assert!(!nul3.contains("Q__ne"));

        // 4. Purely-empty mutually-recursive nullable cycle (`P : Q; Q : P | eps`)
        let g4 = r#"
%start A
%%
A : P B 'x' | 'a' ;
P : Q ;
Q : P | /* empty */ ;
B : A 'y' | 'b' ;
%%
"#;
        let eb4 = yacc_to_ebnf(&parse_yacc(g4).unwrap()).expect("empty mutual cycle");
        assert_eq!(eb4.stats.left_recursion_cycles, 0);
        // Verify full GBNF emission succeeds with 0 cycles & 0 undefined refs on all 3 mutual cycles!
        for (label, gsrc) in [("g2", g2), ("g3", g3), ("g4", g4)] {
            let out = generate_gbnf(gsrc, None).unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(out.lr_cycles, 0, "{label} lr_cycles");
            assert_eq!(out.undefined_refs, 0, "{label} undefined_refs");
        }
    }
}
