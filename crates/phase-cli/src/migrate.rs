use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::fs;
use std::path::Path;
use std::process::{Command, ExitCode};

use phase_codegen::{CompileOptions, Target, compile_to_executable, emit_llvm_ir_with_options};
use phase_graph::{ast_to_graph_with_hir, encode_binary};
use phase_hir::check_program;
use phase_lexer::tokenize;
use phase_parser::parse_program;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SrcLang {
    C,
    Cpp,
    Rust,
    Python,
}

impl SrcLang {
    pub fn from_path(p: &Path) -> Result<Self, String> {
        match p
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("c") => Ok(Self::C),
            Some("cpp" | "cc" | "cxx" | "hpp") => Ok(Self::Cpp),
            Some("rs") => Ok(Self::Rust),
            Some("py") => Ok(Self::Python),
            other => Err(format!(
                "unsupported source extension `{}` (expected .c, .cpp, .rs, or .py)",
                other.unwrap_or("")
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::C => "C",
            Self::Cpp => "C++",
            Self::Rust => "Rust",
            Self::Python => "Python",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum MType {
    Void,
    Bool,
    I32,
    U32,
    I64,
    U64,
    Usize,
    F32,
    F64,
    Slice { is_mut: bool, elem: Box<MType> },
    Struct(String),
}

impl MType {
    fn to_phase(&self) -> String {
        match self {
            MType::Void => "()".into(),
            MType::Bool => "bool".into(),
            MType::I32 => "i32".into(),
            MType::U32 => "u32".into(),
            MType::I64 => "i64".into(),
            MType::U64 => "u64".into(),
            MType::Usize => "usize".into(),
            MType::F32 => "f32".into(),
            MType::F64 => "f64".into(),
            MType::Slice { is_mut, elem } => {
                if *is_mut {
                    format!("&mut [{}]", elem.to_phase())
                } else {
                    format!("&[{}]", elem.to_phase())
                }
            }
            MType::Struct(n) => n.clone(),
        }
    }

    fn is_scalar_numeric(&self) -> bool {
        matches!(
            self,
            MType::I32 | MType::U32 | MType::I64 | MType::U64 | MType::Usize | MType::F32 | MType::F64
        )
    }

    fn is_float(&self) -> bool {
        matches!(self, MType::F32 | MType::F64)
    }

    fn is_int(&self) -> bool {
        matches!(self, MType::I32 | MType::U32 | MType::I64 | MType::U64 | MType::Usize)
    }
}

#[derive(Debug, Clone)]
struct MigratedStruct {
    name: String,
    fields: Vec<(String, MType)>,
}

#[derive(Debug, Clone)]
struct MigratedFn {
    name: String,
    params: Vec<(String, MType)>,
    cpp_vec_params: BTreeSet<usize>,
    ret: MType,
    body_lines: Vec<String>,
}

#[derive(Debug, Clone)]
struct MigratedModule {
    lang: SrcLang,
    structs: Vec<MigratedStruct>,
    fns: Vec<MigratedFn>,
    needs_py_floordiv: bool,
    needs_py_floormod: bool,
    needs_py_ipow: bool,
}

#[derive(Debug, Clone, Default)]
struct PyHelpersNeeded {
    floordiv: bool,
    floormod: bool,
    ipow: bool,
}

fn strip_c_like_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    let mut in_str = false;
    while i < bytes.len() {
        if !in_str && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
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
        if !in_str && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        if ch == '"' {
            in_str = !in_str;
        } else if ch == '\\' && in_str && i + 1 < bytes.len() {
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

fn parse_c_type(raw: &str, known_structs: &BTreeSet<String>) -> Option<MType> {
    let mut s = raw.trim().to_string();
    for strip in [
        "static", "inline", "extern", "constexpr", "volatile", "__restrict", "restrict", "struct",
    ] {
        s = remove_word(&s, strip);
    }
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    // Check pointer / slice `const T *` or `T *` or `const std::vector<T>&`
    if s.contains('*') {
        let is_const = has_word(s, "const");
        let base = remove_word(&s.replace('*', " "), "const");
        let elem = parse_c_type(base.trim(), known_structs)?;
        return Some(MType::Slice {
            is_mut: !is_const,
            elem: Box::new(elem),
        });
    }
    if let Some(rest) = s.find("vector<").map(|i| &s[i + 7..]) {
        if let Some(gt) = rest.find('>') {
            let is_const = has_word(s, "const");
            let elem = parse_c_type(rest[..gt].trim(), known_structs)?;
            return Some(MType::Slice {
                is_mut: !is_const,
                elem: Box::new(elem),
            });
        }
    }
    let norm = remove_word(s, "const")
        .replace('&', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    match norm.as_str() {
        "void" => Some(MType::Void),
        "bool" | "_Bool" => Some(MType::Bool),
        "int" | "signed" | "signed int" | "int32_t" => Some(MType::I32),
        "unsigned" | "unsigned int" | "uint32_t" => Some(MType::U32),
        "long" | "long int" | "long long" | "long long int" | "int64_t" => Some(MType::I64),
        "unsigned long" | "unsigned long long" | "uint64_t" => Some(MType::U64),
        "size_t" => Some(MType::Usize),
        "float" => Some(MType::F32),
        "double" => Some(MType::F64),
        other => {
            if known_structs.contains(other) {
                Some(MType::Struct(other.to_string()))
            } else {
                None
            }
        }
    }
}

fn parse_rust_type(raw: &str, known_structs: &BTreeSet<String>) -> Option<MType> {
    let s = raw.trim();
    if s.is_empty() || s == "()" {
        return Some(MType::Void);
    }
    if let Some(rest) = s.strip_prefix("&mut [").and_then(|x| x.strip_suffix(']')) {
        return Some(MType::Slice {
            is_mut: true,
            elem: Box::new(parse_rust_type(rest, known_structs)?),
        });
    }
    if let Some(rest) = s.strip_prefix("&[").and_then(|x| x.strip_suffix(']')) {
        return Some(MType::Slice {
            is_mut: false,
            elem: Box::new(parse_rust_type(rest, known_structs)?),
        });
    }
    match s {
        "bool" => Some(MType::Bool),
        "i32" => Some(MType::I32),
        "u32" => Some(MType::U32),
        "i64" => Some(MType::I64),
        "u64" => Some(MType::U64),
        "usize" => Some(MType::Usize),
        "f32" => Some(MType::F32),
        "f64" => Some(MType::F64),
        other => {
            if known_structs.contains(other) {
                Some(MType::Struct(other.to_string()))
            } else {
                None
            }
        }
    }
}

fn parse_python_type(raw: &str, known_structs: &BTreeSet<String>) -> Option<MType> {
    let s = raw.trim();
    if s.is_empty() || s == "None" {
        return Some(MType::Void);
    }
    if let Some(inner) = s
        .strip_prefix("list[")
        .or_else(|| s.strip_prefix("List["))
        .and_then(|x| x.strip_suffix(']'))
    {
        return Some(MType::Slice {
            is_mut: false,
            elem: Box::new(parse_python_type(inner, known_structs)?),
        });
    }
    match s {
        "bool" => Some(MType::Bool),
        "int" | "i64" => Some(MType::I64),
        "i32" => Some(MType::I32),
        "u32" => Some(MType::U32),
        "u64" => Some(MType::U64),
        "float" | "f64" => Some(MType::F64),
        "f32" => Some(MType::F32),
        other => {
            if known_structs.contains(other) {
                Some(MType::Struct(other.to_string()))
            } else {
                None
            }
        }
    }
}

fn has_word(s: &str, w: &str) -> bool {
    s.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .any(|tok| tok == w)
}

fn remove_word(s: &str, w: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    let bytes = s.as_bytes();
    while i < bytes.len() {
        if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &s[start..i];
            if word != w {
                out.push_str(word);
            }
        } else {
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn replace_word(s: &str, from: &str, to: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    let bytes = s.as_bytes();
    while i < bytes.len() {
        if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &s[start..i];
            if word == from {
                out.push_str(to);
            } else {
                out.push_str(word);
            }
        } else {
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn find_matching_delim(s: &str, open_idx: usize, open_ch: char, close_ch: char) -> Option<usize> {
    let mut depth = 0i32;
    let mut in_str = false;
    let bytes = s.as_bytes();
    let mut i = open_idx;
    while i < bytes.len() {
        let ch = s[i..].chars().next()?;
        if ch == '"' {
            in_str = !in_str;
        } else if ch == '\\' && in_str {
            i += ch.len_utf8();
            if i < bytes.len() {
                let nxt = s[i..].chars().next()?;
                i += nxt.len_utf8();
            }
            continue;
        } else if !in_str {
            if ch == open_ch {
                depth += 1;
            } else if ch == close_ch {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
        }
        i += ch.len_utf8();
    }
    None
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let bytes = s.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut in_chr = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
        } else if in_chr {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'\'' {
                in_chr = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'\'' => in_chr = true,
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => depth -= 1,
                b',' if depth == 0 => {
                    parts.push(&s[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    parts.push(&s[start..]);
    parts
}

fn contains_char_outside_strings(s: &str, needle: u8) -> bool {
    let bytes = s.as_bytes();
    let mut in_str = false;
    let mut in_chr = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
        } else if in_chr {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'\'' {
                in_chr = false;
            }
        } else {
            if b == b'"' {
                in_str = true;
            } else if b == b'\'' {
                in_chr = true;
            } else if b == needle {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn find_top_level_ternary(s: &str) -> Option<(usize, usize)> {
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut q_pos = None;
    let mut nested_q = 0i32;
    let mut in_str = false;
    let mut in_chr = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if in_chr {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'\'' {
                in_chr = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'\'' => in_chr = true,
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b'?' if depth == 0 => {
                if q_pos.is_none() {
                    q_pos = Some(i);
                } else {
                    nested_q += 1;
                }
            }
            b':' if depth == 0 && q_pos.is_some() => {
                // Skip `::`
                let is_double = (i > 0 && bytes[i - 1] == b':')
                    || (i + 1 < bytes.len() && bytes[i + 1] == b':');
                if !is_double {
                    if nested_q == 0 {
                        return Some((q_pos.unwrap(), i));
                    }
                    nested_q -= 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Translates C/C++ expressions into clean Phase expressions (casts, ternary, math calls, float suffixes).
fn translate_c_expr(expr: &str, var_types: &BTreeMap<String, MType>, target_ty: Option<&MType>) -> String {
    let trimmed_in = expr.trim();
    if trimmed_in.starts_with('(') && trimmed_in.ends_with(')') {
        if find_matching_delim(trimmed_in, 0, '(', ')') == Some(trimmed_in.len() - 1) {
            let inner = &trimmed_in[1..trimmed_in.len() - 1];
            if find_top_level_ternary(inner).is_some() {
                return format!("({})", translate_c_expr(inner, var_types, target_ty));
            }
        }
    }
    if let Some((q_pos, c_pos)) = find_top_level_ternary(trimmed_in) {
        let cond = translate_c_expr(trimmed_in[..q_pos].trim(), var_types, Some(&MType::Bool));
        let t_branch = translate_c_expr(trimmed_in[q_pos + 1..c_pos].trim(), var_types, target_ty);
        let f_branch = translate_c_expr(trimmed_in[c_pos + 1..].trim(), var_types, target_ty);
        return format!("(if {cond} {{ {t_branch} }} else {{ {f_branch} }})");
    }
    let mut s = trimmed_in.to_string();
    // Rewrite parenthesized / subscripted / call-arg nested C ternaries (e.g. `10 + (a > b ? a : b)`).
    if contains_char_outside_strings(&s, b'?') {
        let mut scan = 0usize;
        let mut in_str = false;
        let mut in_chr = false;
        while scan < s.len() {
            let b = s.as_bytes()[scan];
            if in_str {
                if b == b'\\' {
                    scan += 2;
                    continue;
                }
                if b == b'"' {
                    in_str = false;
                }
                scan += 1;
                continue;
            }
            if in_chr {
                if b == b'\\' {
                    scan += 2;
                    continue;
                }
                if b == b'\'' {
                    in_chr = false;
                }
                scan += 1;
                continue;
            }
            if b == b'"' {
                in_str = true;
                scan += 1;
                continue;
            }
            if b == b'\'' {
                in_chr = true;
                scan += 1;
                continue;
            }
            if b == b'(' {
                if let Some(rp) = find_matching_delim(&s, scan, '(', ')') {
                    let inner = &s[scan + 1..rp];
                    if contains_char_outside_strings(inner, b'?') {
                        let prev_is_id = scan > 0
                            && (s.as_bytes()[scan - 1].is_ascii_alphanumeric()
                                || s.as_bytes()[scan - 1] == b'_');
                        let repl = if prev_is_id {
                            let parts: Vec<String> = split_top_level_commas(inner)
                                .into_iter()
                                .map(|arg| {
                                    if contains_char_outside_strings(arg, b'?') {
                                        translate_c_expr(arg, var_types, None)
                                    } else {
                                        arg.trim().to_string()
                                    }
                                })
                                .collect();
                            format!("({})", parts.join(", "))
                        } else {
                            format!("({})", translate_c_expr(inner, var_types, target_ty))
                        };
                        s.replace_range(scan..=rp, &repl);
                        scan += repl.len();
                        continue;
                    }
                }
            } else if b == b'[' {
                if let Some(rb) = find_matching_delim(&s, scan, '[', ']') {
                    let inner = &s[scan + 1..rb];
                    if contains_char_outside_strings(inner, b'?') {
                        let repl = format!("[{}]", translate_c_expr(inner, var_types, None));
                        s.replace_range(scan..=rb, &repl);
                        scan += repl.len();
                        continue;
                    }
                }
            }
            scan += 1;
        }
    }
    // Strip C++ `std::` prefix
    s = s.replace("std::", "");
    // Map common C math functions (`sqrtf` -> `sqrt`, `fabsf` -> `fabs`, `sinf` -> `sin`, etc.)
    for (c_fn, ph_fn) in [
        ("sqrtf", "sqrt"),
        ("sinf", "sin"),
        ("cosf", "cos"),
        ("expf", "exp"),
        ("logf", "log"),
        ("tanhf", "tanh"),
        ("fabsf", "fabs"),
    ] {
        s = replace_word(&s, c_fn, ph_fn);
    }
    // Convert C casts `(double)x`, `(float)x`, `(int32_t)x`, `(uint32_t)x`, `(int64_t)x`, `(uint64_t)x`, `(size_t)x`
    for (c_cast, ph_ty) in [
        ("(double)", "f64"),
        ("(float)", "f32"),
        ("(int64_t)", "i64"),
        ("(uint64_t)", "u64"),
        ("(int32_t)", "i32"),
        ("(uint32_t)", "u32"),
        ("(int)", "i32"),
        ("(unsigned int)", "u32"),
        ("(unsigned)", "u32"),
        ("(size_t)", "usize"),
        ("static_cast<double>", "f64"),
        ("static_cast<float>", "f32"),
        ("static_cast<int32_t>", "i32"),
        ("static_cast<uint32_t>", "u32"),
        ("static_cast<int64_t>", "i64"),
        ("static_cast<uint64_t>", "u64"),
        ("static_cast<size_t>", "usize"),
    ] {
        while let Some(pos) = s.find(c_cast) {
            let after = s[pos + c_cast.len()..].trim_start();
            let (operand, consumed_from_after) = if after.starts_with('(') {
                if let Some(end_p) = find_matching_delim(after, 0, '(', ')') {
                    (&after[..=end_p], end_p + 1)
                } else {
                    break;
                }
            } else {
                let mut end = 0;
                for (ci, ch) in after.char_indices() {
                    if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '[' | ']') {
                        end = ci + ch.len_utf8();
                    } else {
                        break;
                    }
                }
                if end == 0 {
                    break;
                }
                (&after[..end], end)
            };
            let ws_len = s[pos + c_cast.len()..].len() - after.len();
            let replacement = format!("({operand} as {ph_ty})");
            s.replace_range(pos..pos + c_cast.len() + ws_len + consumed_from_after, &replacement);
        }
    }
    // Convert C float literals `1.0f` / `0.5F` -> `1.0f32` / `0.5f32` and `123u` / `123ULL` -> `123u32` / `123u64`
    s = rewrite_c_numeric_literals(&s);
    // Replace `.size()` with `.len`
    s = s.replace(".size()", ".len");

    // Wrap bare `sqrt(...)` / `sin(...)` / etc. cast back to f32 when target is f32
    if target_ty == Some(&MType::F32)
        && (s.contains("sqrt(") || s.contains("sin(") || s.contains("cos(") || s.contains("fabs("))
        && !s.ends_with("as f32)")
    {
        // Only cast single math call expressions
        if (s.starts_with("sqrt(") || s.starts_with("sin(") || s.starts_with("cos(") || s.starts_with("fabs("))
            && s.ends_with(')')
        {
            s = format!("({s} as f32)");
        }
    }

    // Check if expression is a bare integer literal targeting u32/u64/i64/f32/f64
    let _ = var_types;
    if let Some(ty) = target_ty {
        let trimmed = s.trim();
        if trimmed.chars().all(|c| c.is_ascii_digit()) && !trimmed.is_empty() {
            match ty {
                MType::U32 => return format!("{trimmed}u32"),
                MType::U64 => return format!("{trimmed}u64"),
                MType::I64 => return format!("{trimmed}i64"),
                MType::Usize => return format!("{trimmed}usize"),
                MType::F32 => return format!("{trimmed}.0f32"),
                MType::F64 => return format!("{trimmed}.0"),
                _ => {}
            }
        }
    }
    s
}

fn rewrite_c_numeric_literals(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len() + 16);
    let mut i = 0;
    while i < bytes.len() {
        let prev_is_id = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
        if !prev_is_id && bytes[i].is_ascii_digit() {
            let start = i;
            if bytes[i] == b'0' && i + 1 < bytes.len() && matches!(bytes[i + 1], b'x' | b'X') {
                i += 2;
                while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                }
            } else {
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                    i += 1;
                    if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
                        i += 1;
                    }
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            let num = &src[start..i];
            let suf_start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let suf = &src[suf_start..i];
            match suf {
                "f" | "F" => {
                    out.push_str(num);
                    out.push_str("f32");
                }
                "u" | "U" => {
                    out.push_str(num);
                    out.push_str("u32");
                }
                "ul" | "UL" | "ull" | "ULL" => {
                    out.push_str(num);
                    out.push_str("u64");
                }
                "ll" | "LL" | "l" | "L" => {
                    out.push_str(num);
                    out.push_str("i64");
                }
                _ => {
                    out.push_str(num);
                    out.push_str(suf);
                }
            }
        } else {
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn translate_c_block_lines(
    body: &str,
    var_types: &mut BTreeMap<String, MType>,
    known_structs: &BTreeSet<String>,
    ret_ty: &MType,
    indent: usize,
) -> Vec<String> {
    let pad = "  ".repeat(indent);
    let mut out = Vec::new();
    let bytes = body.as_bytes();
    let mut pos = 0usize;

    while pos < bytes.len() {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let rem = &body[pos..];

        // 1. `for (init; cond; step) { ... }`
        if rem.starts_with("for")
            && rem.as_bytes().get(3).is_some_and(|b| b.is_ascii_whitespace() || *b == b'(')
        {
            if let Some(lp) = rem.find('(') {
                if let Some(rp) = find_matching_delim(rem, lp, '(', ')') {
                    let hdr = rem[lp + 1..rp].trim();
                    let after_hdr = rem[rp + 1..].trim_start();
                    let ws_skip = rem[rp + 1..].len() - after_hdr.len();
                    let body_start_rel = rp + 1 + ws_skip;
                    if let Some(lb) = after_hdr.find('{') {
                        if let Some(rb) = find_matching_delim(after_hdr, lb, '{', '}') {
                            let inner_body = &after_hdr[lb + 1..rb];
                            let parts: Vec<&str> = hdr.split(';').collect();
                            if parts.len() == 3 {
                                // Emit init (as `let mut` if decl) + `while cond { body; step }`
                                let init_s = parts[0].trim();
                                let cond_s = parts[1].trim();
                                let step_s = parts[2].trim();
                                if let Some((vname, vty, init_line)) =
                                    try_translate_c_vardecl(init_s, var_types, known_structs, &pad)
                                {
                                    var_types.insert(vname, vty);
                                    out.push(init_line);
                                } else if !init_s.is_empty() {
                                    out.push(format!("{pad}{}", translate_c_stmt_simple(init_s, var_types)));
                                }
                                let cond_ph = if cond_s.is_empty() {
                                    "true".to_string()
                                } else {
                                    translate_c_expr(cond_s, var_types, Some(&MType::Bool))
                                };
                                out.push(format!("{pad}while {cond_ph} {{"));
                                let inner_lines = translate_c_block_lines(
                                    inner_body,
                                    var_types,
                                    known_structs,
                                    ret_ty,
                                    indent + 1,
                                );
                                out.extend(inner_lines);
                                if !step_s.is_empty() {
                                    let inner_pad = "  ".repeat(indent + 1);
                                    out.push(format!(
                                        "{inner_pad}{}",
                                        translate_c_stmt_simple(step_s, var_types)
                                    ));
                                }
                                out.push(format!("{pad}}}"));
                            }
                            pos += body_start_rel + rb + 1;
                            continue;
                        }
                    }
                }
            }
        }

        // 2. `while (cond) { ... }`
        if rem.starts_with("while")
            && rem.as_bytes().get(5).is_some_and(|b| b.is_ascii_whitespace() || *b == b'(')
        {
            if let Some(lp) = rem.find('(') {
                if let Some(rp) = find_matching_delim(rem, lp, '(', ')') {
                    let cond = translate_c_expr(rem[lp + 1..rp].trim(), var_types, Some(&MType::Bool));
                    let after_hdr = rem[rp + 1..].trim_start();
                    let ws_skip = rem[rp + 1..].len() - after_hdr.len();
                    if after_hdr.starts_with('{') {
                        if let Some(rb) = find_matching_delim(after_hdr, 0, '{', '}') {
                            let inner_body = &after_hdr[1..rb];
                            out.push(format!("{pad}while {cond} {{"));
                            out.extend(translate_c_block_lines(
                                inner_body,
                                var_types,
                                known_structs,
                                ret_ty,
                                indent + 1,
                            ));
                            out.push(format!("{pad}}}"));
                            pos += rp + 1 + ws_skip + rb + 1;
                            continue;
                        }
                    }
                }
            }
        }

        // 3. `if (cond) { ... } [else { ... }]`
        if rem.starts_with("if")
            && rem.as_bytes().get(2).is_some_and(|b| b.is_ascii_whitespace() || *b == b'(')
        {
            if let Some(lp) = rem.find('(') {
                if let Some(rp) = find_matching_delim(rem, lp, '(', ')') {
                    let cond = translate_c_expr(rem[lp + 1..rp].trim(), var_types, Some(&MType::Bool));
                    let after_hdr = rem[rp + 1..].trim_start();
                    let ws_skip = rem[rp + 1..].len() - after_hdr.len();
                    if after_hdr.starts_with('{') {
                        if let Some(rb) = find_matching_delim(after_hdr, 0, '{', '}') {
                            let then_body = &after_hdr[1..rb];
                            let mut consumed = rp + 1 + ws_skip + rb + 1;
                            out.push(format!("{pad}if {cond} {{"));
                            out.extend(translate_c_block_lines(
                                then_body,
                                var_types,
                                known_structs,
                                ret_ty,
                                indent + 1,
                            ));
                            // Optional `else if (...) { ... }` chain and/or final `else { ... }`
                            loop {
                                let after_then = rem[consumed..].trim_start();
                                let else_ws = rem[consumed..].len() - after_then.len();
                                if after_then.starts_with("else")
                                    && after_then
                                        .as_bytes()
                                        .get(4)
                                        .is_some_and(|b| b.is_ascii_whitespace() || *b == b'{')
                                {
                                    let after_else = after_then[4..].trim_start();
                                    let e_ws2 = after_then[4..].len() - after_else.len();
                                    if after_else.starts_with("if")
                                        && after_else
                                            .as_bytes()
                                            .get(2)
                                            .is_some_and(|b| b.is_ascii_whitespace() || *b == b'(')
                                    {
                                        if let Some(elp) = after_else.find('(') {
                                            if let Some(erp) = find_matching_delim(after_else, elp, '(', ')') {
                                                let econd = translate_c_expr(
                                                    after_else[elp + 1..erp].trim(),
                                                    var_types,
                                                    Some(&MType::Bool),
                                                );
                                                let after_ehdr = after_else[erp + 1..].trim_start();
                                                let ews3 = after_else[erp + 1..].len() - after_ehdr.len();
                                                if after_ehdr.starts_with('{') {
                                                    if let Some(erb) = find_matching_delim(after_ehdr, 0, '{', '}') {
                                                        let elif_body = &after_ehdr[1..erb];
                                                        out.push(format!("{pad}}} else if {econd} {{"));
                                                        out.extend(translate_c_block_lines(
                                                            elif_body,
                                                            var_types,
                                                            known_structs,
                                                            ret_ty,
                                                            indent + 1,
                                                        ));
                                                        consumed += else_ws + 4 + e_ws2 + erp + 1 + ews3 + erb + 1;
                                                        continue;
                                                    }
                                                }
                                            }
                                        }
                                        break;
                                    } else if after_else.starts_with('{') {
                                        if let Some(erb) = find_matching_delim(after_else, 0, '{', '}') {
                                            let else_body = &after_else[1..erb];
                                            out.push(format!("{pad}}} else {{"));
                                            out.extend(translate_c_block_lines(
                                                else_body,
                                                var_types,
                                                known_structs,
                                                ret_ty,
                                                indent + 1,
                                            ));
                                            consumed += else_ws + 4 + e_ws2 + erb + 1;
                                        }
                                        break;
                                    } else {
                                        break;
                                    }
                                } else {
                                    break;
                                }
                            }
                            out.push(format!("{pad}}}"));
                            pos += consumed;
                            continue;
                        }
                    } else if let Some(semi) = after_hdr.find(';') {
                        let single = after_hdr[..semi].trim();
                        out.push(format!("{pad}if {cond} {{"));
                        let inner_pad = "  ".repeat(indent + 1);
                        if let Some(ret_val) = single.strip_prefix("return") {
                            let rv = ret_val.trim();
                            if rv.is_empty() {
                                out.push(format!("{inner_pad}return"));
                            } else {
                                out.push(format!(
                                    "{inner_pad}return {}",
                                    translate_c_expr(rv, var_types, Some(ret_ty))
                                ));
                            }
                        } else {
                            out.push(format!(
                                "{inner_pad}{}",
                                translate_c_stmt_simple(single, var_types)
                            ));
                        }
                        out.push(format!("{pad}}}"));
                        pos += rp + 1 + ws_skip + semi + 1;
                        continue;
                    }
                }
            }
        }

        // 3b. Bare nested lexical block `{ ... }` -> `if true { ... }` (lexical scope stmt in Phase)
        if rem.starts_with('{') {
            if let Some(rb) = find_matching_delim(rem, 0, '{', '}') {
                let inner_body = &rem[1..rb];
                out.push(format!("{pad}if true {{"));
                let mut inner_vars = var_types.clone();
                out.extend(translate_c_block_lines(
                    inner_body,
                    &mut inner_vars,
                    known_structs,
                    ret_ty,
                    indent + 1,
                ));
                out.push(format!("{pad}}}"));
                pos += rb + 1;
                continue;
            }
        }

        // 4. Simple semicolon-terminated statement
        if let Some(semi) = rem.find(';') {
            let stmt = rem[..semi].trim();
            pos += semi + 1;
            if stmt.is_empty() {
                continue;
            }
            if let Some(ret_rest) = stmt.strip_prefix("return") {
                if ret_rest.is_empty() || ret_rest.starts_with(char::is_whitespace) || ret_rest.starts_with('(') {
                    let rv = ret_rest.trim();
                    if rv.is_empty() {
                        out.push(format!("{pad}return"));
                    } else {
                        out.push(format!(
                            "{pad}return {}",
                            translate_c_expr(rv, var_types, Some(ret_ty))
                        ));
                    }
                    continue;
                }
            }
            if let Some((vname, vty, decl_line)) =
                try_translate_c_vardecl(stmt, var_types, known_structs, &pad)
            {
                var_types.insert(vname, vty);
                out.push(decl_line);
                continue;
            }
            out.push(format!("{pad}{}", translate_c_stmt_simple(stmt, var_types)));
        } else {
            break;
        }
    }
    out
}

fn try_translate_c_vardecl(
    stmt: &str,
    var_types: &BTreeMap<String, MType>,
    known_structs: &BTreeSet<String>,
    pad: &str,
) -> Option<(String, MType, String)> {
    let (lhs, rhs) = stmt.split_once('=')?;
    // Reject `==`, `!=`, `<=`, `>=`, `+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=`, `^=`, `<<=`, `>>=`
    if rhs.starts_with('=')
        || lhs.ends_with(['!', '<', '>', '+', '-', '*', '/', '%', '&', '|', '^'])
    {
        return None;
    }
    let lhs = lhs.trim();
    let mut split_at = lhs.len();
    for (i, c) in lhs.char_indices().rev() {
        if c.is_ascii_alphanumeric() || c == '_' {
            split_at = i;
        } else {
            break;
        }
    }
    if split_at == 0 || split_at >= lhs.len() {
        return None;
    }
    let ty_str = lhs[..split_at].trim();
    let vname = lhs[split_at..].trim();
    let vty = parse_c_type(ty_str, known_structs)?;
    if vty == MType::Void {
        return None;
    }
    let rhs_ph = translate_c_expr(rhs.trim(), var_types, Some(&vty));
    let line = format!("{pad}let mut {vname}: {} = {rhs_ph}", vty.to_phase());
    Some((vname.to_string(), vty, line))
}

fn translate_c_stmt_simple(stmt: &str, var_types: &BTreeMap<String, MType>) -> String {
    let s = stmt.trim();
    if let Some(v) = s.strip_prefix("++").or_else(|| s.strip_suffix("++")) {
        let v = v.trim();
        let one = match var_types.get(v) {
            Some(MType::U32) => "1u32",
            Some(MType::U64) => "1u64",
            Some(MType::I64) => "1i64",
            Some(MType::Usize) => "1usize",
            _ => "1",
        };
        return format!("{v} += {one}");
    }
    if let Some(v) = s.strip_prefix("--").or_else(|| s.strip_suffix("--")) {
        let v = v.trim();
        let one = match var_types.get(v) {
            Some(MType::U32) => "1u32",
            Some(MType::U64) => "1u64",
            Some(MType::I64) => "1i64",
            Some(MType::Usize) => "1usize",
            _ => "1",
        };
        return format!("{v} -= {one}");
    }
    for op in ["+=", "-=", "*=", "/="] {
        if let Some((l, r)) = s.split_once(op) {
            let l_trim = l.trim();
            let lhs_ty = var_types.get(l_trim);
            let r_ph = translate_c_expr(r.trim(), var_types, lhs_ty);
            return format!("{l_trim} {op} {r_ph}");
        }
    }
    for (op, bin) in [
        ("<<=", "<<"),
        (">>=", ">>"),
        ("&=", "&"),
        ("|=", "|"),
        ("^=", "^"),
        ("%=", "%"),
    ] {
        if let Some((l, r)) = s.split_once(op) {
            let l_trim = l.trim();
            let lhs_ty = var_types.get(l_trim);
            let r_ph = translate_c_expr(r.trim(), var_types, lhs_ty);
            return format!("{l_trim} = {l_trim} {bin} ({r_ph})");
        }
    }
    if let Some((l, r)) = s.split_once('=') {
        if !r.starts_with('=') && !l.ends_with(['!', '<', '>', '+', '-', '*', '/', '%', '&', '|', '^']) {
            let l_trim = l.trim();
            let lhs_ty = var_types.get(l_trim);
            let r_ph = translate_c_expr(r.trim(), var_types, lhs_ty);
            return format!("{l_trim} = {r_ph}");
        }
    }
    translate_c_expr(s, var_types, None)
}

fn parse_c_or_cpp_module(src: &str, lang: SrcLang) -> Result<MigratedModule, String> {
    let clean = strip_c_like_comments(src);
    let mut lines_no_pp = String::with_capacity(clean.len());
    for line in clean.lines() {
        let t = line.trim();
        if t.starts_with('#') || t.starts_with("using namespace") || t == "extern \"C\" {" {
            continue;
        }
        lines_no_pp.push_str(line);
        lines_no_pp.push('\n');
    }

    let mut structs = Vec::new();
    let mut known_structs = BTreeSet::new();
    let mut fns = Vec::new();
    let bytes = lines_no_pp.as_bytes();
    let mut pos = 0usize;

    while pos < bytes.len() {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let rem = &lines_no_pp[pos..];

        // Struct definition
        if (rem.starts_with("struct ") || rem.starts_with("typedef struct"))
            && rem.find('{').is_some()
            && rem.find('{') < rem.find(';')
        {
            let lb = rem.find('{').unwrap();
            if let Some(rb) = find_matching_delim(rem, lb, '{', '}') {
                let after = &rem[rb + 1..];
                let semi = after.find(';').unwrap_or(0);
                let alias = after[..semi].trim();
                let before = rem[..lb].trim();
                let sname = if !alias.is_empty() {
                    alias.to_string()
                } else {
                    before.strip_prefix("struct").unwrap_or(before).trim().to_string()
                };
                if !sname.is_empty() {
                    let mut fields = Vec::new();
                    for fraw in rem[lb + 1..rb].split(';') {
                        let fraw = fraw.trim();
                        if fraw.is_empty() {
                            continue;
                        }
                        let mut sp = fraw.len();
                        for (ci, c) in fraw.char_indices().rev() {
                            if c.is_ascii_alphanumeric() || c == '_' {
                                sp = ci;
                            } else {
                                break;
                            }
                        }
                        if sp > 0 && sp < fraw.len() {
                            if let Some(ft) = parse_c_type(fraw[..sp].trim(), &known_structs) {
                                fields.push((fraw[sp..].trim().to_string(), ft));
                            }
                        }
                    }
                    known_structs.insert(sname.clone());
                    structs.push(MigratedStruct {
                        name: sname,
                        fields,
                    });
                }
                pos += rb + 1 + semi + 1;
                continue;
            }
        }

        // Function definition: `ret name(params) { ... }`
        if let Some(lp) = rem.find('(') {
            let semi_before = rem[..lp].find(';');
            if let Some(sb) = semi_before {
                pos += sb + 1;
                continue;
            }
            if let Some(rp) = find_matching_delim(rem, lp, '(', ')') {
                let after_rp = rem[rp + 1..].trim_start();
                let ws_skip = rem[rp + 1..].len() - after_rp.len();
                if after_rp.starts_with('{') {
                    if let Some(rb) = find_matching_delim(after_rp, 0, '{', '}') {
                        let prefix = rem[..lp].trim();
                        let mut sp = prefix.len();
                        for (ci, c) in prefix.char_indices().rev() {
                            if c.is_ascii_alphanumeric() || c == '_' {
                                sp = ci;
                            } else {
                                break;
                            }
                        }
                        if sp > 0 && sp < prefix.len() {
                            let fname = prefix[sp..].trim().to_string();
                            let ret_str = prefix[..sp].trim();
                            if fname != "main" {
                                if let Some(ret_ty) = parse_c_type(ret_str, &known_structs) {
                                    let params_raw = rem[lp + 1..rp].trim();
                                    let mut params = Vec::new();
                                    let mut cpp_vec_params = BTreeSet::new();
                                    let mut var_types = BTreeMap::new();
                                    if !params_raw.is_empty() && params_raw != "void" {
                                        for p in params_raw.split(',') {
                                            let p = p.trim();
                                            let mut psp = p.len();
                                            for (ci, c) in p.char_indices().rev() {
                                                if c.is_ascii_alphanumeric() || c == '_' {
                                                    psp = ci;
                                                } else {
                                                    break;
                                                }
                                            }
                                            if psp > 0 && psp < p.len() {
                                                let pname = p[psp..].trim().to_string();
                                                let pty_s = p[..psp].trim();
                                                if let Some(pty) =
                                                    parse_c_type(pty_s, &known_structs)
                                                {
                                                    if pty_s.contains("vector<") {
                                                        cpp_vec_params.insert(params.len());
                                                    }
                                                    var_types.insert(pname.clone(), pty.clone());
                                                    params.push((pname, pty));
                                                }
                                            }
                                        }
                                    }
                                    let body_src = &after_rp[1..rb];
                                    let body_lines = translate_c_block_lines(
                                        body_src,
                                        &mut var_types,
                                        &known_structs,
                                        &ret_ty,
                                        1,
                                    );
                                    fns.push(MigratedFn {
                                        name: fname,
                                        params,
                                        cpp_vec_params,
                                        ret: ret_ty,
                                        body_lines,
                                    });
                                }
                            }
                        }
                        pos += rp + 1 + ws_skip + rb + 1;
                        continue;
                    }
                }
            }
        }
        // Skip to next semicolon or newline
        if let Some(nl) = rem.find('\n') {
            pos += nl + 1;
        } else {
            break;
        }
    }

    if fns.is_empty() {
        return Err(format!(
            "no migratable {} functions found",
            lang.name()
        ));
    }
    Ok(MigratedModule {
        lang,
        structs,
        fns,
        needs_py_floordiv: false,
        needs_py_floormod: false,
        needs_py_ipow: false,
    })
}

fn find_rust_receiver_start(before: &str) -> usize {
    let bytes = before.as_bytes();
    let mut i = before.len();
    // Skip trailing whitespace before `.`
    while i > 0 && bytes[i - 1].is_ascii_whitespace() {
        i -= 1;
    }
    if i == 0 {
        return 0;
    }
    // Walk backwards over chained balanced `(...)`, `[...]`, or identifier/field segments
    loop {
        if i == 0 {
            break;
        }
        let b = bytes[i - 1];
        if b == b')' || b == b']' {
            let (close_b, open_b) = if b == b')' { (b')', b'(') } else { (b']', b'[') };
            let mut depth = 0i32;
            while i > 0 {
                i -= 1;
                if bytes[i] == close_b {
                    depth += 1;
                } else if bytes[i] == open_b {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
            }
            // Also include any identifier immediately preceding `(` or `[` (e.g. `arr[i]` or `foo(x)`)
            while i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_') {
                i -= 1;
            }
            if i > 0 && bytes[i - 1] == b'.' {
                i -= 1;
                continue;
            }
            break;
        } else if b.is_ascii_alphanumeric() || b == b'_' {
            while i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_') {
                i -= 1;
            }
            if i > 0 && bytes[i - 1] == b'.' {
                i -= 1;
                continue;
            }
            break;
        } else {
            break;
        }
    }
    i
}

fn rust_expr_is_u64(expr: &str, var_types: &BTreeMap<String, MType>) -> bool {
    let t = expr.trim().trim_matches(|c| c == '(' || c == ')').trim();
    if let Some(ty) = var_types.get(t) {
        return *ty == MType::U64 || *ty == MType::I64;
    }
    if t.contains("u64") || t.contains("i64") || t.contains("as u64") {
        return true;
    }
    // Check any referenced variable in expression
    for tok in t.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        if matches!(var_types.get(tok), Some(MType::U64 | MType::I64)) {
            return true;
        }
    }
    false
}

fn translate_rust_expr(expr: &str, var_types: &BTreeMap<String, MType>) -> String {
    let mut s = expr.trim().to_string();
    // Convert method calls: `a.wrapping_add(b)` -> `wrapping_add(a, b)`, `x.rotate_left(k)` -> `rotl32/rotl64(x, k)`, etc.
    s = s.replace(".len()", ".len");
    for method in [
        "wrapping_add",
        "wrapping_sub",
        "wrapping_mul",
        "rotate_left",
        "rotate_right",
    ] {
        let needle = format!(".{method}(");
        while let Some(dot_pos) = s.find(&needle) {
            let arg_lp = dot_pos + needle.len() - 1;
            let Some(arg_rp) = find_matching_delim(&s, arg_lp, '(', ')') else {
                break;
            };
            let arg = s[arg_lp + 1..arg_rp].trim().to_string();
            let before = &s[..dot_pos];
            let rstart = find_rust_receiver_start(before);
            let recv = before[rstart..].trim().to_string();
            let is64 = rust_expr_is_u64(&recv, var_types);
            let builtin = match method {
                "rotate_left" => if is64 { "rotl64" } else { "rotl32" },
                "rotate_right" => if is64 { "rotr64" } else { "rotr32" },
                other => other,
            };
            let repl = format!("{builtin}({recv}, {arg})");
            s.replace_range(rstart..=arg_rp, &repl);
        }
    }
    for method in [
        "swap_bytes",
        "leading_zeros",
        "trailing_zeros",
        "count_ones",
        "sqrt",
        "sin",
        "cos",
        "abs",
    ] {
        let needle = format!(".{method}()");
        while let Some(dot_pos) = s.find(&needle) {
            let before = &s[..dot_pos];
            let rstart = find_rust_receiver_start(before);
            let recv = before[rstart..].trim().to_string();
            let is64 = rust_expr_is_u64(&recv, var_types);
            let builtin = match method {
                "swap_bytes" => if is64 { "bswap64" } else { "bswap32" },
                "leading_zeros" => if is64 { "clz64" } else { "clz32" },
                "trailing_zeros" => if is64 { "ctz64" } else { "ctz32" },
                "count_ones" => if is64 { "popcnt64" } else { "popcnt32" },
                other => other,
            };
            let repl = format!("{builtin}({recv})");
            s.replace_range(rstart..dot_pos + needle.len(), &repl);
        }
    }
    s
}

fn parse_rust_module(src: &str) -> Result<MigratedModule, String> {
    let clean = strip_c_like_comments(src);
    let mut structs = Vec::new();
    let mut known_structs = BTreeSet::new();
    let mut fns = Vec::new();

    let mut pos = 0usize;
    let bytes = clean.as_bytes();
    while pos < bytes.len() {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let rem = &clean[pos..];
        if rem.starts_with("#[") {
            if let Some(rb) = find_matching_delim(rem, 1, '[', ']') {
                pos += rb + 1;
                continue;
            }
        }
        if rem.starts_with("pub struct ") || rem.starts_with("struct ") {
            let after_kw = rem
                .strip_prefix("pub struct ")
                .or_else(|| rem.strip_prefix("struct "))
                .unwrap();
            if let Some(lb) = after_kw.find('{') {
                if let Some(rb) = find_matching_delim(after_kw, lb, '{', '}') {
                    let sname = after_kw[..lb].trim().to_string();
                    let mut fields = Vec::new();
                    for fraw in after_kw[lb + 1..rb].split(',') {
                        let fraw = fraw.trim().strip_prefix("pub ").unwrap_or(fraw.trim());
                        if let Some((fnm, fty_s)) = fraw.split_once(':') {
                            if let Some(ft) = parse_rust_type(fty_s.trim(), &known_structs) {
                                fields.push((fnm.trim().to_string(), ft));
                            }
                        }
                    }
                    known_structs.insert(sname.clone());
                    structs.push(MigratedStruct {
                        name: sname,
                        fields,
                    });
                    let offset = rem.len() - after_kw.len();
                    pos += offset + rb + 1;
                    continue;
                }
            }
        }
        if rem.starts_with("pub fn ") || rem.starts_with("fn ") {
            let after_kw = rem
                .strip_prefix("pub fn ")
                .or_else(|| rem.strip_prefix("fn "))
                .unwrap();
            let kw_off = rem.len() - after_kw.len();
            if let Some(lp) = after_kw.find('(') {
                if let Some(rp) = find_matching_delim(after_kw, lp, '(', ')') {
                    let fname = after_kw[..lp].trim().to_string();
                    let params_raw = after_kw[lp + 1..rp].trim();
                    let after_rp = &after_kw[rp + 1..];
                    if let Some(lb) = after_rp.find('{') {
                        if let Some(rb) = find_matching_delim(after_rp, lb, '{', '}') {
                            let ret_part = after_rp[..lb].trim();
                            let ret_ty = if let Some(r) = ret_part.strip_prefix("->") {
                                parse_rust_type(r.trim(), &known_structs).unwrap_or(MType::Void)
                            } else {
                                MType::Void
                            };
                            if fname != "main" {
                                let mut params = Vec::new();
                                let mut var_types = BTreeMap::new();
                                for p in params_raw.split(',') {
                                    let p = p.trim();
                                    if let Some((pn, pt)) = p.split_once(':') {
                                        let pn = pn.trim().strip_prefix("mut ").unwrap_or(pn.trim());
                                        if let Some(pty) = parse_rust_type(pt.trim(), &known_structs)
                                        {
                                            var_types.insert(pn.to_string(), pty.clone());
                                            params.push((pn.to_string(), pty));
                                        }
                                    }
                                }
                                let body_raw = &after_rp[lb + 1..rb];
                                let mut body_lines = Vec::new();
                                for line in body_raw.lines() {
                                    let t = line.trim();
                                    if t.is_empty() {
                                        continue;
                                    }
                                    // Track local `let [mut] v [: ty] = rhs` types for width-aware method lowering
                                    let cleaned = t.trim_end_matches(';');
                                    if let Some(rest_let) = cleaned.strip_prefix("let ") {
                                        let r2 = rest_let.trim().strip_prefix("mut ").unwrap_or(rest_let.trim());
                                        if let Some((lhs_l, rhs_l)) = r2.split_once('=') {
                                            if let Some((vn, vt)) = lhs_l.split_once(':') {
                                                if let Some(ty) = parse_rust_type(vt.trim(), &known_structs) {
                                                    var_types.insert(vn.trim().to_string(), ty);
                                                }
                                            } else {
                                                let vn = lhs_l.trim();
                                                if rust_expr_is_u64(rhs_l, &var_types) {
                                                    var_types.insert(vn.to_string(), MType::U64);
                                                }
                                            }
                                        }
                                    }
                                    let translated = translate_rust_expr(cleaned, &var_types);
                                    body_lines.push(format!("  {translated}"));
                                }
                                fns.push(MigratedFn {
                                    name: fname,
                                    params,
                                    cpp_vec_params: BTreeSet::new(),
                                    ret: ret_ty,
                                    body_lines,
                                });
                            }
                            pos += kw_off + rp + 1 + rb + 1;
                            continue;
                        }
                    }
                }
            }
        }
        if let Some(nl) = rem.find('\n') {
            pos += nl + 1;
        } else {
            break;
        }
    }

    if fns.is_empty() {
        return Err("no migratable Rust functions found".into());
    }
    Ok(MigratedModule {
        lang: SrcLang::Rust,
        structs,
        fns,
        needs_py_floordiv: false,
        needs_py_floormod: false,
        needs_py_ipow: false,
    })
}

/// Finds a top-level keyword (delimited by whitespace) outside parentheses/brackets.
fn find_top_level_kw(s: &str, kw: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let klen = kw.len();
    let mut depth = 0i32;
    let mut i = 0usize;
    while i + klen <= bytes.len() {
        match bytes[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            _ if depth == 0 && s[i..].starts_with(kw) => {
                let before_ok = i == 0 || bytes[i - 1].is_ascii_whitespace() || bytes[i - 1] == b'(';
                let after_ok = i + klen == bytes.len()
                    || bytes[i + klen].is_ascii_whitespace()
                    || bytes[i + klen] == b')';
                if before_ok && after_ok {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Splits a top-level binary operator `op` outside parentheses/brackets (rightmost for left-assoc).
fn rfind_top_level_op(s: &str, op: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let olen = op.len();
    let mut depth = 0i32;
    let mut found = None;
    let mut i = 0usize;
    while i + olen <= bytes.len() {
        match bytes[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            _ if depth == 0 && s[i..].starts_with(op) => {
                found = Some(i);
                i += olen;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    found
}

fn split_top_level_py_comparisons(s: &str) -> Vec<(String, String)> {
    // Returns pairs `(operand, op_after_operand)` where last entry has empty op.
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut out = Vec::new();
    let mut seg_start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            _ if depth == 0 => {
                let op_opt = if s[i..].starts_with("<=") {
                    Some("<=")
                } else if s[i..].starts_with(">=") {
                    Some(">=")
                } else if s[i..].starts_with("==") {
                    Some("==")
                } else if s[i..].starts_with("!=") {
                    Some("!=")
                } else if bytes[i] == b'<'
                    && !s[i..].starts_with("<<")
                    && (i == 0 || bytes[i - 1] != b'<')
                {
                    Some("<")
                } else if bytes[i] == b'>'
                    && !s[i..].starts_with(">>")
                    && (i == 0 || bytes[i - 1] != b'>')
                {
                    Some(">")
                } else {
                    None
                };
                if let Some(op) = op_opt {
                    out.push((s[seg_start..i].trim().to_string(), op.to_string()));
                    i += op.len();
                    seg_start = i;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }
    out.push((s[seg_start..].trim().to_string(), String::new()));
    out
}

fn rfind_top_level_add_sub(s: &str) -> Option<(usize, char)> {
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut found = None;
    for i in 0..bytes.len() {
        match bytes[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b'+' | b'-' if depth == 0 => {
                // Skip unary sign at start or immediately following another operator / keyword,
                // or exponent sign like `1e-5` / `1E+5`.
                let prev_nonws = bytes[..i]
                    .iter()
                    .rposition(|b| !b.is_ascii_whitespace())
                    .map(|p| (p, bytes[p]));
                let is_unary = match prev_nonws {
                    None => true,
                    Some((p, ch)) => {
                        if matches!(
                            ch,
                            b'+' | b'-' | b'*' | b'/' | b'%' | b'(' | b'[' | b',' | b'=' | b'<'
                                | b'>' | b'!' | b'&' | b'|' | b'^' | b':' | b'~'
                        ) {
                            true
                        } else if (ch == b'e' || ch == b'E') && p > 0 && bytes[p - 1].is_ascii_digit() {
                            true
                        } else {
                            // Check trailing keyword like `not -x`, `or -x`, `and -x`
                            let before = s[..=p].trim_end();
                            ["and", "or", "not", "if", "else", "return"]
                                .iter()
                                .any(|kw| {
                                    before.ends_with(kw)
                                        && (before.len() == kw.len()
                                            || !before.as_bytes()[before.len() - kw.len() - 1]
                                                .is_ascii_alphanumeric())
                                })
                        }
                    }
                };
                if !is_unary {
                    found = Some((i, bytes[i] as char));
                }
            }
            _ => {}
        }
    }
    found
}

fn rfind_top_level_mul_op(s: &str) -> Option<(usize, &'static str)> {
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut found = None;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            _ if depth == 0 => {
                if s[i..].starts_with("//") {
                    found = Some((i, "//"));
                    i += 2;
                    continue;
                } else if s[i..].starts_with("**") {
                    i += 2;
                    continue;
                } else if bytes[i] == b'*' {
                    found = Some((i, "*"));
                } else if bytes[i] == b'/' {
                    found = Some((i, "/"));
                } else if bytes[i] == b'%' {
                    found = Some((i, "%"));
                }
            }
            _ => {}
        }
        i += 1;
    }
    found
}

fn find_top_level_pow(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        match bytes[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b'*' if depth == 0 && bytes[i + 1] == b'*' => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

fn translate_py_expr(expr: &str, helpers: &mut PyHelpersNeeded) -> String {
    let mut s = expr.trim().to_string();
    if s.is_empty() {
        return s;
    }
    // Strip matching outer parens and translate recursively
    if s.starts_with('(') && s.ends_with(')') {
        if find_matching_delim(&s, 0, '(', ')') == Some(s.len() - 1) {
            let inner = translate_py_expr(&s[1..s.len() - 1], helpers);
            return format!("({inner})");
        }
    }
    // 1. Python inline ternary: `<t_val> if <cond> else <f_val>`
    if let Some(if_pos) = find_top_level_kw(&s, "if") {
        let rest_after_if = &s[if_pos + 2..];
        if let Some(else_rel) = find_top_level_kw(rest_after_if, "else") {
            let t_val = translate_py_expr(s[..if_pos].trim(), helpers);
            let cond = translate_py_expr(rest_after_if[..else_rel].trim(), helpers);
            let f_val = translate_py_expr(rest_after_if[else_rel + 4..].trim(), helpers);
            return format!("(if {cond} {{ {t_val} }} else {{ {f_val} }})");
        }
    }
    // 2. Boolean `or` (lowest binary precedence)
    if let Some(pos) = find_top_level_kw(&s, "or") {
        let lhs = translate_py_expr(s[..pos].trim(), helpers);
        let rhs = translate_py_expr(s[pos + 2..].trim(), helpers);
        return format!("({lhs} || {rhs})");
    }
    // 3. Boolean `and`
    if let Some(pos) = find_top_level_kw(&s, "and") {
        let lhs = translate_py_expr(s[..pos].trim(), helpers);
        let rhs = translate_py_expr(s[pos + 3..].trim(), helpers);
        return format!("({lhs} && {rhs})");
    }
    // 4. Unary `not`
    if let Some(rest) = s.strip_prefix("not") {
        if rest.starts_with(char::is_whitespace) || rest.starts_with('(') {
            return format!("!({})", translate_py_expr(rest.trim(), helpers));
        }
    }
    // 5. Comparisons (including Python chained comparisons `0 < x < 10` -> `((0 < x) && (x < 10))`)
    let cmp_parts = split_top_level_py_comparisons(&s);
    if cmp_parts.len() >= 2 {
        let mut clauses = Vec::new();
        for w in 0..cmp_parts.len() - 1 {
            let lhs = translate_py_expr(&cmp_parts[w].0, helpers);
            let op = &cmp_parts[w].1;
            let rhs = translate_py_expr(&cmp_parts[w + 1].0, helpers);
            clauses.push(format!("({lhs} {op} {rhs})"));
        }
        return if clauses.len() == 1 {
            clauses.into_iter().next().unwrap()
        } else {
            format!("({})", clauses.join(" && "))
        };
    }
    // 6. Bitwise `|`, `^`, `&`, shifts `<<`, `>>`
    for op in ["|", "^", "&", "<<", ">>"] {
        if let Some(pos) = rfind_top_level_op(&s, op) {
            let lhs = translate_py_expr(s[..pos].trim(), helpers);
            let rhs = translate_py_expr(s[pos + op.len()..].trim(), helpers);
            return format!("({lhs} {op} {rhs})");
        }
    }
    // 7. Additive `+`, `-` (strictly LOWER precedence than `*`, `/`, `//`, `%` -> fixes `a + b // c`!)
    if let Some((pos, op)) = rfind_top_level_add_sub(&s) {
        let lhs = translate_py_expr(s[..pos].trim(), helpers);
        let rhs = translate_py_expr(s[pos + 1..].trim(), helpers);
        return format!("({lhs} {op} {rhs})");
    }
    // 8. Multiplicative `*`, `/`, `//`, `%` (left-associative equal precedence)
    if let Some((pos, op)) = rfind_top_level_mul_op(&s) {
        let lhs = translate_py_expr(s[..pos].trim(), helpers);
        let rhs = translate_py_expr(s[pos + op.len()..].trim(), helpers);
        return match op {
            "//" => {
                helpers.floordiv = true;
                format!("__py_floordiv({lhs}, {rhs})")
            }
            "%" => {
                helpers.floormod = true;
                format!("__py_floormod({lhs}, {rhs})")
            }
            _ => format!("({lhs} {op} {rhs})"),
        };
    }
    // 9. Unary `-` / `+` (lower precedence than `**` in Python: `-a ** 2` == `-(a ** 2)`)
    if let Some(rest) = s.strip_prefix('-') {
        let r = rest.trim();
        if !r.is_empty() && !r.chars().all(|c| c.is_ascii_digit() || c == '.') {
            return format!("-({})", translate_py_expr(r, helpers));
        }
    }
    // 10. Exponentiation `**` (right-associative)
    if let Some(pos) = find_top_level_pow(&s) {
        let lhs = translate_py_expr(s[..pos].trim(), helpers);
        let rhs = translate_py_expr(s[pos + 2..].trim(), helpers);
        let is_float = lhs.contains('.') || rhs.contains('.') || lhs.contains("as f64") || rhs.contains("as f64");
        return if is_float {
            format!("pow({lhs}, {rhs})")
        } else {
            helpers.ipow = true;
            format!("__py_ipow({lhs}, {rhs})")
        };
    }

    // Rewrite parenthesized sub-expressions, function call arguments (e.g. `abs(a + b // d)`),
    // and subscript expressions (`xs[a + b // 2]`), skipping string literals.
    let mut scan = 0usize;
    let mut in_str = false;
    let mut in_chr = false;
    while scan < s.len() {
        let b = s.as_bytes()[scan];
        if in_str {
            if b == b'\\' {
                scan += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            scan += 1;
            continue;
        }
        if in_chr {
            if b == b'\\' {
                scan += 2;
                continue;
            }
            if b == b'\'' {
                in_chr = false;
            }
            scan += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            scan += 1;
            continue;
        }
        if b == b'\'' {
            in_chr = true;
            scan += 1;
            continue;
        }
        if b == b'(' {
            if let Some(rp) = find_matching_delim(&s, scan, '(', ')') {
                let inner = &s[scan + 1..rp];
                let prev_is_id = scan > 0
                    && (s.as_bytes()[scan - 1].is_ascii_alphanumeric()
                        || s.as_bytes()[scan - 1] == b'_');
                let repl = if prev_is_id {
                    if inner.trim().is_empty() {
                        "()".to_string()
                    } else {
                        let args: Vec<String> = split_top_level_commas(inner)
                            .into_iter()
                            .map(|arg| translate_py_expr(arg, helpers))
                            .collect();
                        format!("({})", args.join(", "))
                    }
                } else {
                    format!("({})", translate_py_expr(inner, helpers))
                };
                s.replace_range(scan..=rp, &repl);
                scan += repl.len();
                continue;
            }
        } else if b == b'[' {
            if let Some(rb) = find_matching_delim(&s, scan, '[', ']') {
                let inner = &s[scan + 1..rb];
                if !inner.trim().is_empty() {
                    let parts: Vec<String> = split_top_level_commas(inner)
                        .into_iter()
                        .map(|part| translate_py_expr(part, helpers))
                        .collect();
                    let repl = format!("[{}]", parts.join(", "));
                    s.replace_range(scan..=rb, &repl);
                    scan += repl.len();
                    continue;
                }
            }
        }
        scan += 1;
    }

    s = s.replace("math.", "");
    s = replace_word(&s, "True", "true");
    s = replace_word(&s, "False", "false");
    s = replace_word(&s, "and", "&&");
    s = replace_word(&s, "or", "||");
    s = replace_word(&s, "not", "!");
    // `len(xs)` -> `(xs.len as i64)`
    while let Some(pos) = s.find("len(") {
        let lp = pos + 3;
        if let Some(rp) = find_matching_delim(&s, lp, '(', ')') {
            let arg = s[lp + 1..rp].trim().to_string();
            s.replace_range(pos..=rp, &format!("({arg}.len as i64)"));
        } else {
            break;
        }
    }
    // `float(x)` -> `(x as f64)`, `int(x)` -> `(x as i64)`
    for (py_cast, ph_ty) in [("float(", "f64"), ("int(", "i64")] {
        while let Some(pos) = s.find(py_cast) {
            let prev_ok = pos == 0
                || !(s.as_bytes()[pos - 1].is_ascii_alphanumeric()
                    || s.as_bytes()[pos - 1] == b'_');
            if !prev_ok {
                break;
            }
            let lp = pos + py_cast.len() - 1;
            if let Some(rp) = find_matching_delim(&s, lp, '(', ')') {
                let arg = translate_py_expr(s[lp + 1..rp].trim(), helpers);
                s.replace_range(pos..=rp, &format!("({arg} as {ph_ty})"));
            } else {
                break;
            }
        }
    }
    s
}

fn parse_python_module(src: &str) -> Result<MigratedModule, String> {
    let known_structs = BTreeSet::new();
    let mut fns = Vec::new();
    let mut py_helpers = PyHelpersNeeded::default();
    let lines: Vec<&str> = src.lines().collect();
    let mut i = 0usize;

    while i < lines.len() {
        let trimmed = lines[i].trim();
        if let Some(rest) = trimmed.strip_prefix("def ") {
            if let (Some(lp), Some(rp)) = (rest.find('('), rest.rfind(')')) {
                let fname = rest[..lp].trim().to_string();
                let params_raw = rest[lp + 1..rp].trim();
                let after_rp = rest[rp + 1..].trim();
                let ret_ty = if let Some(ar) = after_rp.strip_prefix("->") {
                    let rstr = ar.trim().trim_end_matches(':').trim();
                    parse_python_type(rstr, &known_structs).unwrap_or(MType::F64)
                } else {
                    MType::F64
                };
                let mut params = Vec::new();
                let mut declared: BTreeSet<String> = BTreeSet::new();
                if !params_raw.is_empty() {
                    for p in params_raw.split(',') {
                        let p = p.trim();
                        if p.is_empty() {
                            continue;
                        }
                        if let Some((pn, pt)) = p.split_once(':') {
                            let pty =
                                parse_python_type(pt.trim(), &known_structs).unwrap_or(MType::F64);
                            declared.insert(pn.trim().to_string());
                            params.push((pn.trim().to_string(), pty));
                        } else {
                            declared.insert(p.to_string());
                            params.push((p.to_string(), MType::F64));
                        }
                    }
                }
                i += 1;
                // Collect indented body lines using exact raw column indentation (works for 2-space, 4-space, tabs!)
                let mut raw_body: Vec<(usize, String)> = Vec::new();
                while i < lines.len() {
                    let l = lines[i];
                    let lt = l.trim();
                    if lt.is_empty() || lt.starts_with('#') {
                        i += 1;
                        continue;
                    }
                    let ind: usize = l
                        .chars()
                        .take_while(|c| *c == ' ' || *c == '\t')
                        .map(|c| if c == '\t' { 4 } else { 1 })
                        .sum();
                    if ind == 0 {
                        break;
                    }
                    let code = lt.split('#').next().unwrap_or("").trim().to_string();
                    if !code.is_empty() {
                        raw_body.push((ind, code));
                    }
                    i += 1;
                }

                // Translate indentation blocks into `{ ... }` Phase statements using an exact
                // (raw_indent, emit_depth, optional_loop_step) stack!
                let mut body_lines = Vec::new();
                let mut open_blocks: Vec<(usize, usize, Option<String>)> = Vec::new();
                for (raw_ind, code) in &raw_body {
                    while let Some(&(top_ind, top_depth, _)) = open_blocks.last() {
                        if *raw_ind <= top_ind {
                            let (_, _, epilogue) = open_blocks.pop().unwrap();
                            if let Some(ep) = epilogue {
                                body_lines.push(format!("{}{ep}", "  ".repeat(top_depth + 1)));
                            }
                            let continues_if = *raw_ind == top_ind
                                && (code.starts_with("else:") || code.starts_with("elif "));
                            if !continues_if {
                                body_lines.push(format!("{}}}", "  ".repeat(top_depth)));
                            }
                        } else {
                            break;
                        }
                    }
                    let depth = open_blocks.len() + 1;
                    let pad = "  ".repeat(depth);
                    if let Some(for_rest) = code.strip_prefix("for ").and_then(|x| x.strip_suffix(':'))
                    {
                        if let Some((var, iter)) = for_rest.split_once(" in ") {
                            let var = var.trim();
                            let iter = iter.trim();
                            declared.insert(var.to_string());
                            if let Some(rng) = iter
                                .strip_prefix("range(")
                                .and_then(|x| x.strip_suffix(')'))
                            {
                                let rparts: Vec<&str> = rng.split(',').collect();
                                if rparts.len() == 1 {
                                    let hi = translate_py_expr(rparts[0], &mut py_helpers);
                                    body_lines.push(format!("{pad}for {var} in 0i64..{hi} {{"));
                                    open_blocks.push((*raw_ind, depth, None));
                                } else if rparts.len() == 2 {
                                    let lo = translate_py_expr(rparts[0], &mut py_helpers);
                                    let hi = translate_py_expr(rparts[1], &mut py_helpers);
                                    body_lines.push(format!("{pad}for {var} in {lo}..{hi} {{"));
                                    open_blocks.push((*raw_ind, depth, None));
                                } else {
                                    let lo = translate_py_expr(rparts[0], &mut py_helpers);
                                    let hi = translate_py_expr(rparts[1], &mut py_helpers);
                                    let st = translate_py_expr(rparts[2], &mut py_helpers);
                                    let cmp = if st.trim().starts_with('-') { ">" } else { "<" };
                                    body_lines.push(format!("{pad}let mut {var}: i64 = {lo}"));
                                    body_lines.push(format!("{pad}while {var} {cmp} {hi} {{"));
                                    open_blocks.push((*raw_ind, depth, Some(format!("{var} += {st}"))));
                                }
                                continue;
                            }
                        }
                    }
                    if let Some(cond) = code.strip_prefix("while ").and_then(|x| x.strip_suffix(':')) {
                        body_lines.push(format!(
                            "{pad}while {} {{",
                            translate_py_expr(cond, &mut py_helpers)
                        ));
                        open_blocks.push((*raw_ind, depth, None));
                        continue;
                    }
                    if let Some(cond) = code.strip_prefix("if ").and_then(|x| x.strip_suffix(':')) {
                        body_lines.push(format!(
                            "{pad}if {} {{",
                            translate_py_expr(cond, &mut py_helpers)
                        ));
                        open_blocks.push((*raw_ind, depth, None));
                        continue;
                    }
                    if let Some(cond) = code.strip_prefix("elif ").and_then(|x| x.strip_suffix(':')) {
                        body_lines.push(format!(
                            "{pad}}} else if {} {{",
                            translate_py_expr(cond, &mut py_helpers)
                        ));
                        open_blocks.push((*raw_ind, depth, None));
                        continue;
                    }
                    if code == "else:" {
                        body_lines.push(format!("{pad}}} else {{"));
                        open_blocks.push((*raw_ind, depth, None));
                        continue;
                    }
                    if let Some(rv) = code.strip_prefix("return") {
                        let rv = rv.trim();
                        if rv.is_empty() {
                            body_lines.push(format!("{pad}return"));
                        } else {
                            body_lines.push(format!(
                                "{pad}return {}",
                                translate_py_expr(rv, &mut py_helpers)
                            ));
                        }
                        continue;
                    }
                    // Compound assignment
                    let mut handled_compound = false;
                    for op in ["+=", "-=", "*=", "/="] {
                        if let Some((l, r)) = code.split_once(op) {
                            body_lines.push(format!(
                                "{pad}{} {op} {}",
                                l.trim(),
                                translate_py_expr(r, &mut py_helpers)
                            ));
                            handled_compound = true;
                            break;
                        }
                    }
                    if handled_compound {
                        continue;
                    }
                    // Assignment or typed local `x: int = expr` / `x = expr`
                    if let Some((l, r)) = code.split_once('=') {
                        if !r.starts_with('=') && !l.ends_with(['!', '<', '>']) {
                            let l = l.trim();
                            let r_ph = translate_py_expr(r, &mut py_helpers);
                            if let Some((vn, vt)) = l.split_once(':') {
                                let vn = vn.trim();
                                let pty = parse_python_type(vt.trim(), &known_structs)
                                    .unwrap_or(MType::F64);
                                if declared.insert(vn.to_string()) {
                                    body_lines.push(format!(
                                        "{pad}let mut {vn}: {} = {r_ph}",
                                        pty.to_phase()
                                    ));
                                } else {
                                    body_lines.push(format!("{pad}{vn} = {r_ph}"));
                                }
                            } else if !l.contains('[') && declared.insert(l.to_string()) {
                                let rhs_t = r_ph.trim();
                                let inferred = if rhs_t.contains('.') {
                                    "f64"
                                } else if rhs_t.chars().all(|c| c.is_ascii_digit() || c == '-')
                                    || rhs_t.starts_with("__py_floordiv(")
                                    || rhs_t.starts_with("__py_floormod(")
                                    || rhs_t.starts_with("__py_ipow(")
                                {
                                    "i64"
                                } else {
                                    ""
                                };
                                if inferred.is_empty() {
                                    body_lines.push(format!("{pad}let mut {l} = {r_ph}"));
                                } else {
                                    body_lines.push(format!("{pad}let mut {l}: {inferred} = {r_ph}"));
                                }
                            } else {
                                body_lines.push(format!("{pad}{l} = {r_ph}"));
                            }
                            continue;
                        }
                    }
                    body_lines.push(format!(
                        "{pad}{}",
                        translate_py_expr(code, &mut py_helpers)
                    ));
                }
                while let Some((_, top_depth, epilogue)) = open_blocks.pop() {
                    if let Some(ep) = epilogue {
                        body_lines.push(format!("{}{ep}", "  ".repeat(top_depth + 1)));
                    }
                    body_lines.push(format!("{}}}", "  ".repeat(top_depth)));
                }

                if fname != "main" {
                    fns.push(MigratedFn {
                        name: fname,
                        params,
                        cpp_vec_params: BTreeSet::new(),
                        ret: ret_ty,
                        body_lines,
                    });
                }
                continue;
            }
        }
        i += 1;
    }

    if fns.is_empty() {
        return Err("no migratable Python `def` functions found".into());
    }
    Ok(MigratedModule {
        lang: SrcLang::Python,
        structs: Vec::new(),
        fns,
        needs_py_floordiv: py_helpers.floordiv,
        needs_py_floormod: py_helpers.floormod,
        needs_py_ipow: py_helpers.ipow,
    })
}

fn emit_phase_from_migrated(m: &MigratedModule, orig_name: &str) -> String {
    let mut out = String::with_capacity(4096);
    writeln!(
        out,
        "// Auto-migrated from {} (`{orig_name}`) by `phasec migrate`",
        m.lang.name()
    )
    .unwrap();
    out.push('\n');

    if m.needs_py_floordiv {
        out.push_str(
r#"fn __py_floordiv(a: i64, b: i64) -> i64 {
  let q: i64 = a / b
  let r: i64 = a % b
  if r != 0i64 && ((r < 0i64) != (b < 0i64)) {
    q - 1i64
  } else {
    q
  }
}

"#,
        );
    }
    if m.needs_py_floormod {
        out.push_str(
r#"fn __py_floormod(a: i64, b: i64) -> i64 {
  let r: i64 = a % b
  if r != 0i64 && ((r < 0i64) != (b < 0i64)) {
    r + b
  } else {
    r
  }
}

"#,
        );
    }
    if m.needs_py_ipow {
        out.push_str(
r#"fn __py_ipow(base: i64, exp: i64) -> i64 {
  if exp < 0i64 {
    return 0i64
  }
  let mut res: i64 = 1i64
  let mut b: i64 = base
  let mut e: i64 = exp
  while e > 0i64 {
    if (e & 1i64) != 0i64 {
      res = res * b
    }
    e = e >> 1i64
    if e > 0i64 {
      b = b * b
    }
  }
  res
}

"#,
        );
    }

    for s in &m.structs {
        writeln!(out, "#repr(C)").unwrap();
        writeln!(out, "#orig_sym(\"{}\")", s.name).unwrap();
        writeln!(out, "pub copy struct {} {{", s.name).unwrap();
        for (fnm, fty) in &s.fields {
            writeln!(out, "  pub {fnm}: {},", fty.to_phase()).unwrap();
        }
        writeln!(out, "}}\n").unwrap();
    }

    for f in &m.fns {
        writeln!(out, "#orig_sym(\"{}\")", f.name).unwrap();
        let plist: Vec<String> = f
            .params
            .iter()
            .map(|(pn, pt)| format!("{pn}: {}", pt.to_phase()))
            .collect();
        if f.ret == MType::Void {
            writeln!(out, "pub fn {}({}) {{", f.name, plist.join(", ")).unwrap();
        } else {
            writeln!(
                out,
                "pub fn {}({}) -> {} {{",
                f.name,
                plist.join(", "),
                f.ret.to_phase()
            )
            .unwrap();
        }
        for line in &f.body_lines {
            writeln!(out, "{line}").unwrap();
        }
        writeln!(out, "}}\n").unwrap();
    }
    out
}

/// Generates a deterministic SplitMix64 value for differential testing.
fn sm64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[derive(Debug, Clone)]
enum TestArg {
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    Usize(usize),
    F32(f32),
    F64(f64),
    SliceF32(Vec<f32>),
    SliceF64(Vec<f64>),
    SliceI32(Vec<i32>),
    SliceU32(Vec<u32>),
}

fn gen_test_vectors(f: &MigratedFn, count: usize) -> Option<Vec<Vec<TestArg>>> {
    if !f.ret.is_scalar_numeric() {
        return None;
    }
    // Check all params are supported scalar or 1D numeric slice (optionally paired with len param)
    for (_, pt) in &f.params {
        match pt {
            MType::I32 | MType::U32 | MType::I64 | MType::U64 | MType::Usize | MType::F32 | MType::F64 => {}
            MType::Slice { is_mut: false, elem }
                if matches!(elem.as_ref(), MType::F32 | MType::F64 | MType::I32 | MType::U32) => {}
            _ => return None,
        }
    }

    let mut seed = 0xCAFE_BABE_1234_5678u64;
    let mut vectors = Vec::with_capacity(count);
    for idx in 0..count {
        let arr_len = match idx {
            0 => 1usize,
            1 => 4usize,
            2 => 8usize,
            _ => 4 + (sm64(&mut seed) as usize % 13),
        };
        let mut args = Vec::with_capacity(f.params.len());
        let has_slice = f.params.iter().any(|(_, t)| matches!(t, MType::Slice { .. }));
        for (pi, (pname, pt)) in f.params.iter().enumerate() {
            let is_len_param = has_slice
                && matches!(pname.as_str(), "n" | "len" | "count" | "size")
                && pt.is_int();
            let v = if is_len_param {
                match pt {
                    MType::I32 => TestArg::I32(arr_len as i32),
                    MType::U32 => TestArg::U32(arr_len as u32),
                    MType::I64 => TestArg::I64(arr_len as i64),
                    MType::U64 => TestArg::U64(arr_len as u64),
                    _ => TestArg::Usize(arr_len),
                }
            } else {
                let r = sm64(&mut seed);
                match pt {
                    MType::I32 => {
                        // Vary signs independently across params so `(-7, 2)` and `(7, -2)` are ALWAYS covered!
                        let edge_a = [0, 1, -1, -7, 7, -7, 7, 16, -12, 31];
                        let edge_b = [0, 1, -1, 2, -2, -2, 2, 5, 3, -4];
                        let x = if idx < edge_a.len() {
                            if pi % 2 == 0 { edge_a[idx] } else { edge_b[idx] }
                        } else {
                            ((r % 200) as i32) - 100
                        };
                        TestArg::I32(x)
                    }
                    MType::U32 => {
                        let vals = [0u32, 1, 2, 7, 16, 255, 0x1234_5678];
                        let x = if idx < vals.len() {
                            vals[idx]
                        } else {
                            (r as u32) & 0x0FFF_FFFF
                        };
                        TestArg::U32(x)
                    }
                    MType::I64 => {
                        // Explicitly cover mixed-sign pairs `(-7, 2)`, `(7, -2)`, `(-7, -2)`, `(7, 2)`!
                        let edge_a = [0i64, 1, -1, -7, 7, -7, 7, 10, -12, 32];
                        let edge_b = [0i64, 1, -1, 2, -2, -2, 2, 3, 5, -3];
                        let x = if idx < edge_a.len() {
                            if pi % 2 == 0 { edge_a[idx] } else { edge_b[idx] }
                        } else {
                            ((r % 65) as i64) - 32
                        };
                        TestArg::I64(x)
                    }
                    MType::U64 => {
                        let x = if idx == 0 { 0 } else { r & 0x0FFF_FFFF };
                        TestArg::U64(x)
                    }
                    MType::Usize => TestArg::Usize((r as usize) % 32 + 1),
                    MType::F32 => {
                        let vals = [0.0f32, 1.0, -1.5, 2.5, 0.25, 4.0];
                        let x = if idx < vals.len() {
                            vals[idx]
                        } else {
                            (((r % 2000) as f32) - 1000.0) * 0.01
                        };
                        TestArg::F32(x)
                    }
                    MType::F64 => {
                        let vals = [0.0f64, 1.0, -1.5, 2.5, 0.25, 4.0];
                        let x = if idx < vals.len() {
                            vals[idx]
                        } else {
                            (((r % 2000) as f64) - 1000.0) * 0.01
                        };
                        TestArg::F64(x)
                    }
                    MType::Slice { elem, .. } => match elem.as_ref() {
                        MType::F32 => TestArg::SliceF32(
                            (0..arr_len)
                                .map(|_| (((sm64(&mut seed) % 200) as f32) - 100.0) * 0.1)
                                .collect(),
                        ),
                        MType::F64 => TestArg::SliceF64(
                            (0..arr_len)
                                .map(|_| (((sm64(&mut seed) % 200) as f64) - 100.0) * 0.1)
                                .collect(),
                        ),
                        MType::I32 => TestArg::SliceI32(
                            (0..arr_len)
                                .map(|_| ((sm64(&mut seed) % 100) as i32) - 50)
                                .collect(),
                        ),
                        MType::U32 => TestArg::SliceU32(
                            (0..arr_len)
                                .map(|_| (sm64(&mut seed) % 1000) as u32)
                                .collect(),
                        ),
                        _ => return None,
                    },
                    _ => return None,
                }
            };
            args.push(v);
        }
        vectors.push(args);
    }
    Some(vectors)
}

fn verify_migrated_equivalence(
    orig_path: &Path,
    orig_src: &str,
    migrated: &MigratedModule,
    phase_src: &str,
) -> Result<(usize, usize), String> {
    let tmp = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
    let mut testable: Vec<(&MigratedFn, Vec<Vec<TestArg>>)> = Vec::new();
    for f in &migrated.fns {
        if let Some(vecs) = gen_test_vectors(f, 32) {
            testable.push((f, vecs));
        }
    }
    if testable.is_empty() {
        return Err("no differentially verifiable numeric functions found in migrated module".into());
    }

    // 1. Build & run Phase migrated driver
    let mut ph_driver = String::from(phase_src);
    ph_driver.push_str("\npub fn main() {\n  region diff_r {\n");
    for (fi, (f, vecs)) in testable.iter().enumerate() {
        for (vi, args) in vecs.iter().enumerate() {
            let mut call_args = Vec::new();
            for (ai, arg) in args.iter().enumerate() {
                match arg {
                    TestArg::I32(x) => call_args.push(format!("{x}i32")),
                    TestArg::U32(x) => call_args.push(format!("{x}u32")),
                    TestArg::I64(x) => call_args.push(format!("{x}i64")),
                    TestArg::U64(x) => call_args.push(format!("{x}u64")),
                    TestArg::Usize(x) => call_args.push(format!("{x}usize")),
                    TestArg::F32(x) => call_args.push(format!("{x:.6}f32")),
                    TestArg::F64(x) => call_args.push(format!("{x:.12}")),
                    TestArg::SliceF32(vs) => {
                        let nm = format!("s_{fi}_{vi}_{ai}");
                        writeln!(ph_driver, "    let mut {nm} = alloc<f32>({}) in diff_r", vs.len()).unwrap();
                        for (k, v) in vs.iter().enumerate() {
                            writeln!(ph_driver, "    {nm}[{k}] = {v:.6}f32").unwrap();
                        }
                        call_args.push(nm);
                    }
                    TestArg::SliceF64(vs) => {
                        let nm = format!("s_{fi}_{vi}_{ai}");
                        writeln!(ph_driver, "    let mut {nm} = alloc<f64>({}) in diff_r", vs.len()).unwrap();
                        for (k, v) in vs.iter().enumerate() {
                            writeln!(ph_driver, "    {nm}[{k}] = {v:.12}").unwrap();
                        }
                        call_args.push(nm);
                    }
                    TestArg::SliceI32(vs) => {
                        let nm = format!("s_{fi}_{vi}_{ai}");
                        writeln!(ph_driver, "    let mut {nm} = alloc<i32>({}) in diff_r", vs.len()).unwrap();
                        for (k, v) in vs.iter().enumerate() {
                            writeln!(ph_driver, "    {nm}[{k}] = {v}i32").unwrap();
                        }
                        call_args.push(nm);
                    }
                    TestArg::SliceU32(vs) => {
                        let nm = format!("s_{fi}_{vi}_{ai}");
                        writeln!(ph_driver, "    let mut {nm} = alloc<u32>({}) in diff_r", vs.len()).unwrap();
                        for (k, v) in vs.iter().enumerate() {
                            writeln!(ph_driver, "    {nm}[{k}] = {v}u32").unwrap();
                        }
                        call_args.push(nm);
                    }
                }
            }
            let rvar = format!("res_{fi}_{vi}");
            writeln!(
                ph_driver,
                "    let {rvar}: {} = {}({})",
                f.ret.to_phase(),
                f.name,
                call_args.join(", ")
            )
            .unwrap();
            match &f.ret {
                MType::F32 => writeln!(ph_driver, "    print_f64({rvar} as f64)").unwrap(),
                MType::F64 => writeln!(ph_driver, "    print_f64({rvar})").unwrap(),
                _ => writeln!(ph_driver, "    print_i64({rvar} as i64)").unwrap(),
            }
        }
    }
    ph_driver.push_str("  }\n}\n");

    let toks = tokenize(0, &ph_driver).map_err(|e| format!("phase diff lex: {e}"))?;
    let prog = parse_program(&toks).map_err(|ds| format!("phase diff parse: {ds:?}"))?;
    let hir = check_program(&prog).map_err(|ds| {
        format!(
            "phase diff hir: {}",
            ds.iter()
                .map(|d| format!("{}: {}", d.code, d.message))
                .collect::<Vec<_>>()
                .join("; ")
        )
    })?;
    let ir = emit_llvm_ir_with_options(&prog, &hir, Target::NativeArm64, "migrated_diff.ph", false, 2)
        .map_err(|e| format!("phase diff codegen: {e}"))?;
    let ph_bin = tmp.path().join("migrated_phase_bin");
    let runtime_c_path = crate::rt_cache::cached_runtime_object(
        Target::NativeArm64,
        2,
        false,
        true,
    );
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level: 2,
        sanitize: false,
        emit_obj: false,
        runtime_c_path,
        extra_c_sources: Vec::new(),
    };
    compile_to_executable(&ir, &opts, &ph_bin).map_err(|e| format!("phase diff link: {e}"))?;
    let ph_out = Command::new(&ph_bin)
        .output()
        .map_err(|e| format!("exec migrated phase: {e}"))?;
    if !ph_out.status.success() {
        return Err(format!(
            "migrated phase binary failed: {}",
            String::from_utf8_lossy(&ph_out.stderr)
        ));
    }
    let ph_lines: Vec<String> = String::from_utf8_lossy(&ph_out.stdout)
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();

    // Helper to strip an existing `main(...) { ... }` definition from original C/C++/Rust source
    // so the verification harness can supply its own `main`.
    let strip_orig_main_braced = |src: &str, lang: SrcLang| -> String {
        let mut out = src.to_string();
        let mut search = 0usize;
        while let Some(rel) = out[search..].find("main") {
            let mpos = search + rel;
            let before_ok = mpos == 0
                || !(out.as_bytes()[mpos - 1].is_ascii_alphanumeric()
                    || out.as_bytes()[mpos - 1] == b'_');
            let after_m = &out[mpos + 4..];
            let after_ok = after_m.trim_start().starts_with('(');
            if before_ok && after_ok {
                let lp = mpos + 4 + (after_m.len() - after_m.trim_start().len());
                if let Some(rp) = find_matching_delim(&out, lp, '(', ')') {
                    let after_rp = &out[rp + 1..];
                    let trimmed = after_rp.trim_start();
                    // Allow optional Rust `-> ...` before `{`
                    let brace_rel = trimmed.find('{');
                    let semi_rel = trimmed.find(';');
                    if let Some(br) = brace_rel {
                        if semi_rel.is_none() || br < semi_rel.unwrap() {
                            let lb = rp + 1 + (after_rp.len() - trimmed.len()) + br;
                            if let Some(rb) = find_matching_delim(&out, lb, '{', '}') {
                                // Walk back to start of line containing `main`
                                let line_start = out[..mpos].rfind('\n').map(|p| p + 1).unwrap_or(0);
                                let _ = lang;
                                out.replace_range(line_start..=rb, "");
                                search = line_start;
                                continue;
                            }
                        }
                    }
                }
            }
            search = mpos + 4;
        }
        out
    };

    // 2. Build & run ORIGINAL language driver!
    let orig_lines = match migrated.lang {
        SrcLang::C | SrcLang::Cpp => {
            let mut drv = String::new();
            drv.push_str("#include <stdio.h>\n#include <stdint.h>\n#include <stddef.h>\n#include <math.h>\n");
            if migrated.lang == SrcLang::Cpp {
                drv.push_str("#include <vector>\n");
            }
            drv.push_str(&strip_orig_main_braced(orig_src, migrated.lang));
            drv.push_str("\nint main(void) {\n");
            for (fi, (f, vecs)) in testable.iter().enumerate() {
                for (vi, args) in vecs.iter().enumerate() {
                    let mut cargs = Vec::new();
                    for (ai, arg) in args.iter().enumerate() {
                        let is_cpp_vec =
                            migrated.lang == SrcLang::Cpp && f.cpp_vec_params.contains(&ai);
                        match arg {
                            TestArg::I32(x) => cargs.push(format!("(int32_t){x}")),
                            TestArg::U32(x) => cargs.push(format!("(uint32_t){x}u")),
                            TestArg::I64(x) => cargs.push(format!("(int64_t){x}LL")),
                            TestArg::U64(x) => cargs.push(format!("(uint64_t){x}ULL")),
                            TestArg::Usize(x) => cargs.push(format!("(size_t){x}u")),
                            TestArg::F32(x) => cargs.push(format!("(float){x:.6}f")),
                            TestArg::F64(x) => cargs.push(format!("(double){x:.12}")),
                            TestArg::SliceF32(vs) => {
                                let nm = format!("a_{fi}_{vi}_{ai}");
                                let elems: Vec<String> = vs.iter().map(|v| format!("{v:.6}f")).collect();
                                if is_cpp_vec {
                                    writeln!(drv, "  std::vector<float> {nm} = {{ {} }};", elems.join(", ")).unwrap();
                                } else {
                                    writeln!(drv, "  float {nm}[] = {{ {} }};", elems.join(", ")).unwrap();
                                }
                                cargs.push(nm);
                            }
                            TestArg::SliceF64(vs) => {
                                let nm = format!("a_{fi}_{vi}_{ai}");
                                let elems: Vec<String> = vs.iter().map(|v| format!("{v:.12}")).collect();
                                if is_cpp_vec {
                                    writeln!(drv, "  std::vector<double> {nm} = {{ {} }};", elems.join(", ")).unwrap();
                                } else {
                                    writeln!(drv, "  double {nm}[] = {{ {} }};", elems.join(", ")).unwrap();
                                }
                                cargs.push(nm);
                            }
                            TestArg::SliceI32(vs) => {
                                let nm = format!("a_{fi}_{vi}_{ai}");
                                let elems: Vec<String> = vs.iter().map(|v| v.to_string()).collect();
                                if is_cpp_vec {
                                    writeln!(drv, "  std::vector<int32_t> {nm} = {{ {} }};", elems.join(", ")).unwrap();
                                } else {
                                    writeln!(drv, "  int32_t {nm}[] = {{ {} }};", elems.join(", ")).unwrap();
                                }
                                cargs.push(nm);
                            }
                            TestArg::SliceU32(vs) => {
                                let nm = format!("a_{fi}_{vi}_{ai}");
                                let elems: Vec<String> = vs.iter().map(|v| format!("{v}u")).collect();
                                if is_cpp_vec {
                                    writeln!(drv, "  std::vector<uint32_t> {nm} = {{ {} }};", elems.join(", ")).unwrap();
                                } else {
                                    writeln!(drv, "  uint32_t {nm}[] = {{ {} }};", elems.join(", ")).unwrap();
                                }
                                cargs.push(nm);
                            }
                        }
                    }
                    if f.ret.is_float() {
                        writeln!(drv, "  printf(\"%.12g\\n\", (double){}({}));", f.name, cargs.join(", ")).unwrap();
                    } else {
                        writeln!(drv, "  printf(\"%lld\\n\", (long long)(int64_t){}({}));", f.name, cargs.join(", ")).unwrap();
                    }
                }
            }
            drv.push_str("  return 0;\n}\n");
            let is_cpp = migrated.lang == SrcLang::Cpp;
            let src_file = tmp.path().join(if is_cpp { "orig.cpp" } else { "orig.c" });
            let bin_file = tmp.path().join("orig_c_bin");
            fs::write(&src_file, &drv).map_err(|e| format!("write orig c: {e}"))?;
            let mut cmd = Command::new(if is_cpp { "clang++" } else { "clang" });
            if is_cpp {
                cmd.arg("-std=c++20");
            }
            let st = cmd
                .args([
                    "-O2",
                    if cfg!(target_arch = "aarch64") { "-mcpu=native" } else { "-march=native" },
                    src_file.to_str().unwrap(),
                    "-o",
                    bin_file.to_str().unwrap(),
                    "-lm",
                ])
                .output()
                .map_err(|e| format!("compile orig C/C++: {e}"))?;
            if !st.status.success() {
                return Err(format!(
                    "compile orig C/C++ failed: {}",
                    String::from_utf8_lossy(&st.stderr)
                ));
            }
            let out = Command::new(&bin_file)
                .output()
                .map_err(|e| format!("run orig C/C++: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "run orig C/C++ failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            String::from_utf8_lossy(&out.stdout)
                .lines()
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
        }
        SrcLang::Rust => {
            let mut drv = strip_orig_main_braced(orig_src, SrcLang::Rust);
            drv.push_str("\nfn main() {\n");
            for (fi, (f, vecs)) in testable.iter().enumerate() {
                for (vi, args) in vecs.iter().enumerate() {
                    let mut rargs = Vec::new();
                    for (ai, arg) in args.iter().enumerate() {
                        match arg {
                            TestArg::I32(x) => rargs.push(format!("{x}i32")),
                            TestArg::U32(x) => rargs.push(format!("{x}u32")),
                            TestArg::I64(x) => rargs.push(format!("{x}i64")),
                            TestArg::U64(x) => rargs.push(format!("{x}u64")),
                            TestArg::Usize(x) => rargs.push(format!("{x}usize")),
                            TestArg::F32(x) => rargs.push(format!("{x:.6}f32")),
                            TestArg::F64(x) => rargs.push(format!("{x:.12}f64")),
                            TestArg::SliceF32(vs) => {
                                let nm = format!("a_{fi}_{vi}_{ai}");
                                let es: Vec<String> = vs.iter().map(|v| format!("{v:.6}f32")).collect();
                                writeln!(drv, "  let {nm} = [{}];", es.join(", ")).unwrap();
                                rargs.push(format!("&{nm}"));
                            }
                            TestArg::SliceF64(vs) => {
                                let nm = format!("a_{fi}_{vi}_{ai}");
                                let es: Vec<String> = vs.iter().map(|v| format!("{v:.12}f64")).collect();
                                writeln!(drv, "  let {nm} = [{}];", es.join(", ")).unwrap();
                                rargs.push(format!("&{nm}"));
                            }
                            TestArg::SliceI32(vs) => {
                                let nm = format!("a_{fi}_{vi}_{ai}");
                                let es: Vec<String> = vs.iter().map(|v| format!("{v}i32")).collect();
                                writeln!(drv, "  let {nm} = [{}];", es.join(", ")).unwrap();
                                rargs.push(format!("&{nm}"));
                            }
                            TestArg::SliceU32(vs) => {
                                let nm = format!("a_{fi}_{vi}_{ai}");
                                let es: Vec<String> = vs.iter().map(|v| format!("{v}u32")).collect();
                                writeln!(drv, "  let {nm} = [{}];", es.join(", ")).unwrap();
                                rargs.push(format!("&{nm}"));
                            }
                        }
                    }
                    if f.ret.is_float() {
                        writeln!(drv, "  println!(\"{{:.12}}\", {}({}) as f64);", f.name, rargs.join(", ")).unwrap();
                    } else {
                        writeln!(drv, "  println!(\"{{}}\", {}({}) as i64);", f.name, rargs.join(", ")).unwrap();
                    }
                }
            }
            drv.push_str("}\n");
            let rs_file = tmp.path().join("orig.rs");
            let bin_file = tmp.path().join("orig_rs_bin");
            fs::write(&rs_file, &drv).map_err(|e| format!("write orig.rs: {e}"))?;
            let st = Command::new("rustc")
                .args(["-O", rs_file.to_str().unwrap(), "-o", bin_file.to_str().unwrap()])
                .output()
                .map_err(|e| format!("compile orig rust: {e}"))?;
            if !st.status.success() {
                return Err(format!(
                    "compile orig rust failed: {}",
                    String::from_utf8_lossy(&st.stderr)
                ));
            }
            let out = Command::new(&bin_file)
                .output()
                .map_err(|e| format!("run orig rust: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "run orig rust failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            String::from_utf8_lossy(&out.stdout)
                .lines()
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
        }
        SrcLang::Python => {
            let mut drv = String::from("import math\n");
            drv.push_str(orig_src);
            drv.push('\n');
            for (f, vecs) in &testable {
                for args in vecs {
                    let mut pargs = Vec::new();
                    for arg in args {
                        match arg {
                            TestArg::I32(x) => pargs.push(x.to_string()),
                            TestArg::U32(x) => pargs.push(x.to_string()),
                            TestArg::I64(x) => pargs.push(x.to_string()),
                            TestArg::U64(x) => pargs.push(x.to_string()),
                            TestArg::Usize(x) => pargs.push(x.to_string()),
                            TestArg::F32(x) => pargs.push(format!("{x:.6}")),
                            TestArg::F64(x) => pargs.push(format!("{x:.12}")),
                            TestArg::SliceF32(vs) => {
                                let es: Vec<String> = vs.iter().map(|v| format!("{v:.6}")).collect();
                                pargs.push(format!("[{}]", es.join(", ")));
                            }
                            TestArg::SliceF64(vs) => {
                                let es: Vec<String> = vs.iter().map(|v| format!("{v:.12}")).collect();
                                pargs.push(format!("[{}]", es.join(", ")));
                            }
                            TestArg::SliceI32(vs) => {
                                let es: Vec<String> = vs.iter().map(|v| v.to_string()).collect();
                                pargs.push(format!("[{}]", es.join(", ")));
                            }
                            TestArg::SliceU32(vs) => {
                                let es: Vec<String> = vs.iter().map(|v| v.to_string()).collect();
                                pargs.push(format!("[{}]", es.join(", ")));
                            }
                        }
                    }
                    writeln!(drv, "print({}({}))", f.name, pargs.join(", ")).unwrap();
                }
            }
            let py_file = tmp.path().join("orig_diff.py");
            fs::write(&py_file, &drv).map_err(|e| format!("write orig.py: {e}"))?;
            let out = Command::new("python3")
                .arg(&py_file)
                .output()
                .map_err(|e| format!("run python3: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "run python3 failed on {}: {}",
                    orig_path.display(),
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            String::from_utf8_lossy(&out.stdout)
                .lines()
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
        }
    };

    if ph_lines.len() != orig_lines.len() {
        return Err(format!(
            "differential output count mismatch: phase={} vs orig={}",
            ph_lines.len(),
            orig_lines.len()
        ));
    }

    let mut line_idx = 0usize;
    let mut total_checks = 0usize;
    for (f, vecs) in &testable {
        for (vi, _) in vecs.iter().enumerate() {
            let p_s = &ph_lines[line_idx];
            let o_s = &orig_lines[line_idx];
            line_idx += 1;
            total_checks += 1;
            if f.ret.is_float() {
                let pv: f64 = p_s
                    .parse()
                    .map_err(|_| format!("non-numeric phase float `{p_s}`"))?;
                let ov: f64 = o_s
                    .parse()
                    .map_err(|_| format!("non-numeric orig float `{o_s}`"))?;
                if !pv.is_finite() || !ov.is_finite() {
                    return Err(format!(
                        "non-finite float output in {} vector #{vi}: phase={p_s} orig={o_s}",
                        f.name
                    ));
                }
                let tol = if f.ret == MType::F32 { 1e-4 } else { 1e-7 };
                let diff = (pv - ov).abs();
                let denom = ov.abs().max(1.0);
                if diff / denom > tol {
                    return Err(format!(
                        "float mismatch in {} vector #{vi}: phase={pv} vs orig={ov} (rel={:.3e} > {tol:.1e})",
                        f.name,
                        diff / denom
                    ));
                }
            } else {
                let pv: i64 = p_s
                    .parse()
                    .map_err(|_| format!("non-integer phase output `{p_s}`"))?;
                let ov: i64 = o_s
                    .parse()
                    .map_err(|_| format!("non-integer orig output `{o_s}`"))?;
                if pv != ov {
                    return Err(format!(
                        "bit mismatch in {} vector #{vi}: phase={pv} vs orig={ov}",
                        f.name
                    ));
                }
            }
        }
    }

    Ok((testable.len(), total_checks))
}

pub fn cmd_migrate(
    input: &Path,
    out: Option<&Path>,
    lossless: bool,
    verify_equiv: bool,
) -> ExitCode {
    let lang = match SrcLang::from_path(input) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    let orig_src = match fs::read_to_string(input) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read `{}`: {e}", input.display());
            return ExitCode::from(1);
        }
    };
    let migrated = match lang {
        SrcLang::C | SrcLang::Cpp => parse_c_or_cpp_module(&orig_src, lang),
        SrcLang::Rust => parse_rust_module(&orig_src),
        SrcLang::Python => parse_python_module(&orig_src),
    };
    let migrated = match migrated {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: migration failed: {e}");
            return ExitCode::from(1);
        }
    };

    let orig_name = input
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("input");
    let raw_phase = emit_phase_from_migrated(&migrated, orig_name);

    // Verify migrated Phase source parses AND type-checks cleanly!
    let toks = match tokenize(0, &raw_phase) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: migrated Phase lex error: {e}\n--- emitted ---\n{raw_phase}");
            return ExitCode::from(1);
        }
    };
    let prog = match parse_program(&toks) {
        Ok(p) => p,
        Err(ds) => {
            eprintln!("error: migrated Phase parse error: {ds:?}\n--- emitted ---\n{raw_phase}");
            return ExitCode::from(1);
        }
    };
    if let Err(ds) = check_program(&prog) {
        for d in &ds {
            eprintln!("error[{}]: {}", d.code, d.message);
        }
        eprintln!("--- emitted ---\n{raw_phase}");
        return ExitCode::from(1);
    }

    // Auto-format emitted Phase via canonical `phase_agent::format_program` and re-verify.
    let formatted_phase = phase_agent::format_program(&prog);
    let fmt_toks = match tokenize(0, &formatted_phase) {
        Ok(t) => t,
        Err(e) => {
            eprintln!(
                "error: formatted migrated Phase lex error: {e}\n--- formatted ---\n{formatted_phase}"
            );
            return ExitCode::from(1);
        }
    };
    let fmt_prog = match parse_program(&fmt_toks) {
        Ok(p) => p,
        Err(ds) => {
            eprintln!(
                "error: formatted migrated Phase parse error: {ds:?}\n--- formatted ---\n{formatted_phase}"
            );
            return ExitCode::from(1);
        }
    };
    let hir = match check_program(&fmt_prog) {
        Ok(h) => h,
        Err(ds) => {
            for d in &ds {
                eprintln!("error[{}]: {}", d.code, d.message);
            }
            eprintln!("--- formatted ---\n{formatted_phase}");
            return ExitCode::from(1);
        }
    };

    if let Some(dest) = out {
        if let Err(e) = fs::write(dest, &formatted_phase) {
            eprintln!("error: failed to write `{}`: {e}", dest.display());
            return ExitCode::from(1);
        }
        if lossless {
            let phir_path = dest.with_extension("phir");
            let gir = ast_to_graph_with_hir(&fmt_prog, Some(&hir), orig_name);
            match encode_binary(&gir) {
                Ok(bytes) => {
                    if let Err(e) = fs::write(&phir_path, &bytes) {
                        eprintln!("error: failed to write `{}`: {e}", phir_path.display());
                        return ExitCode::from(1);
                    }
                    println!(
                        "Wrote lossless canonical PHIR metadata: {} ({} bytes)",
                        phir_path.display(),
                        bytes.len()
                    );
                }
                Err(e) => {
                    eprintln!("error: failed to encode PHIR: {e}");
                    return ExitCode::from(1);
                }
            }
        }
        println!(
            "Migrated {} -> {} ({} struct(s), {} fn(s), HIR verified OK)",
            input.display(),
            dest.display(),
            migrated.structs.len(),
            migrated.fns.len()
        );
    } else {
        print!("{formatted_phase}");
    }

    if verify_equiv {
        match verify_migrated_equivalence(input, &orig_src, &migrated, &formatted_phase) {
            Ok((n_fns, n_vecs)) => {
                println!(
                    "EQUIV VERIFIED ({}): {n_fns} fn(s), {n_vecs}/{n_vecs} differential vectors matched (0 mismatches)",
                    lang.name()
                );
            }
            Err(e) => {
                eprintln!("error: --verify-equiv FAILED: {e}");
                return ExitCode::from(1);
            }
        }
    }

    ExitCode::SUCCESS
}
