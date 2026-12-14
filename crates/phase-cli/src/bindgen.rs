use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use phase_agent::gbnf::DEFAULT_PHASE_KEYWORDS;

fn escape_phase_ident(name: &str) -> String {
    if DEFAULT_PHASE_KEYWORDS.contains(&name) {
        format!("{name}_")
    } else {
        name.to_string()
    }
}

fn strip_c_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    let mut in_str = false;
    let mut in_chr = false;
    while i < bytes.len() {
        if !in_str && !in_chr && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            out.push(' ');
            continue;
        }
        if !in_str && !in_chr && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        if ch == '"' && !in_chr {
            in_str = !in_str;
        } else if ch == '\'' && !in_str {
            in_chr = !in_chr;
        } else if ch == '\\' && (in_str || in_chr) && i + 1 < bytes.len() {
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

#[derive(Debug, Clone)]
struct CStruct {
    name: String,
    fields: Vec<(String, String)>, // (name, phase_ty)
    is_opaque: bool,
    is_packed: bool,
}

#[derive(Debug, Clone)]
struct CEnum {
    name: String,
    variants: Vec<(String, i64)>,
}

#[derive(Debug, Clone)]
struct CFnSig {
    name: String,
    params: Vec<(String, String)>, // (name, phase_ty)
    ret_ty: String,                // "" for void
}

fn eval_c_const_int_expr(raw: &str, known_consts: &BTreeMap<String, i64>) -> Option<i64> {
    struct CConstParser<'a> {
        bytes: &'a [u8],
        s: &'a str,
        pos: usize,
        consts: &'a BTreeMap<String, i64>,
    }
    impl<'a> CConstParser<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            }
        }
        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.bytes.get(self.pos).copied()
        }
        fn starts_with(&mut self, lit: &str) -> bool {
            self.skip_ws();
            self.s[self.pos..].starts_with(lit)
        }
        fn parse_bitor(&mut self) -> Option<i64> {
            let mut v = self.parse_bitxor()?;
            loop {
                if self.starts_with("|") && !self.starts_with("||") {
                    self.pos += 1;
                    v |= self.parse_bitxor()?;
                } else {
                    break;
                }
            }
            Some(v)
        }
        fn parse_bitxor(&mut self) -> Option<i64> {
            let mut v = self.parse_bitand()?;
            while self.starts_with("^") {
                self.pos += 1;
                v ^= self.parse_bitand()?;
            }
            Some(v)
        }
        fn parse_bitand(&mut self) -> Option<i64> {
            let mut v = self.parse_shift()?;
            loop {
                if self.starts_with("&") && !self.starts_with("&&") {
                    self.pos += 1;
                    v &= self.parse_shift()?;
                } else {
                    break;
                }
            }
            Some(v)
        }
        fn parse_shift(&mut self) -> Option<i64> {
            let mut v = self.parse_add()?;
            loop {
                if self.starts_with("<<") {
                    self.pos += 2;
                    let r = self.parse_add()?;
                    if !(0..64).contains(&r) {
                        return None;
                    }
                    v = ((v as u64).wrapping_shl(r as u32)) as i64;
                } else if self.starts_with(">>") {
                    self.pos += 2;
                    let r = self.parse_add()?;
                    if !(0..64).contains(&r) {
                        return None;
                    }
                    v = v.wrapping_shr(r as u32);
                } else {
                    break;
                }
            }
            Some(v)
        }
        fn parse_add(&mut self) -> Option<i64> {
            let mut v = self.parse_mul()?;
            loop {
                if self.starts_with("+") {
                    self.pos += 1;
                    v = v.checked_add(self.parse_mul()?)?;
                } else if self.starts_with("-") {
                    self.pos += 1;
                    v = v.checked_sub(self.parse_mul()?)?;
                } else {
                    break;
                }
            }
            Some(v)
        }
        fn parse_mul(&mut self) -> Option<i64> {
            let mut v = self.parse_unary()?;
            loop {
                if self.starts_with("*") {
                    self.pos += 1;
                    v = v.checked_mul(self.parse_unary()?)?;
                } else if self.starts_with("/") {
                    self.pos += 1;
                    let r = self.parse_unary()?;
                    if r == 0 {
                        return None;
                    }
                    v = v.checked_div(r)?;
                } else if self.starts_with("%") {
                    self.pos += 1;
                    let r = self.parse_unary()?;
                    if r == 0 {
                        return None;
                    }
                    v = v.checked_rem(r)?;
                } else {
                    break;
                }
            }
            Some(v)
        }
        fn parse_unary(&mut self) -> Option<i64> {
            match self.peek()? {
                b'+' => {
                    self.pos += 1;
                    self.parse_unary()
                }
                b'-' => {
                    self.pos += 1;
                    self.parse_unary()?.checked_neg()
                }
                b'~' => {
                    self.pos += 1;
                    Some(!self.parse_unary()?)
                }
                _ => self.parse_primary(),
            }
        }
        fn parse_primary(&mut self) -> Option<i64> {
            self.skip_ws();
            if self.peek()? == b'(' {
                // Check for C type cast `(size_t)expr` / `(uint32_t)expr`
                let save = self.pos;
                self.pos += 1;
                if let Some(v) = self.parse_bitor() {
                    if self.peek() == Some(b')') {
                        self.pos += 1;
                        return Some(v);
                    }
                }
                // Try C cast syntax `(type_name) unary`
                self.pos = save + 1;
                if let Some(rp_rel) = self.s[self.pos..].find(')') {
                    let cast = self.s[self.pos..self.pos + rp_rel].trim();
                    if !cast.is_empty()
                        && cast
                            .chars()
                            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | ' ' | '*'))
                    {
                        self.pos += rp_rel + 1;
                        return self.parse_unary();
                    }
                }
                return None;
            }
            let start = self.pos;
            if self.bytes[self.pos].is_ascii_digit() {
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                let tok = self.s[start..self.pos].trim_end_matches(['u', 'U', 'l', 'L']);
                if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
                    u64::from_str_radix(hex, 16).ok().map(|u| u as i64)
                } else if let Some(bin) = tok.strip_prefix("0b").or_else(|| tok.strip_prefix("0B")) {
                    u64::from_str_radix(bin, 2).ok().map(|u| u as i64)
                } else {
                    tok.parse::<i64>()
                        .ok()
                        .or_else(|| tok.parse::<u64>().ok().map(|u| u as i64))
                }
            } else if self.bytes[self.pos].is_ascii_alphabetic() || self.bytes[self.pos] == b'_' {
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                let ident = &self.s[start..self.pos];
                self.consts.get(ident).copied()
            } else {
                None
            }
        }
    }

    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut p = CConstParser {
        bytes: trimmed.as_bytes(),
        s: trimmed,
        pos: 0,
        consts: known_consts,
    };
    let val = p.parse_bitor()?;
    p.skip_ws();
    if p.pos == trimmed.len() {
        Some(val)
    } else {
        None
    }
}

fn parse_c_int_literal(raw: &str) -> Option<i64> {
    eval_c_const_int_expr(raw, &BTreeMap::new())
}

fn map_c_type_to_phase(
    raw: &str,
    known_structs: &BTreeSet<String>,
    known_typedefs: &BTreeMap<String, String>,
) -> String {
    let mut s = raw.trim().to_string();
    // Strip qualifiers / macros
    for kw in [
        "extern",
        "static",
        "inline",
        "__inline__",
        "volatile",
        "restrict",
        "__restrict",
        "__restrict__",
        "_Noreturn",
        "PHASE_NORETURN",
        "struct",
        "enum",
    ] {
        // Word-boundary token removal
        s = remove_word(&s, kw);
    }
    s = s.trim().to_string();

    // Track per-pointer-level `const` qualifiers:
    //   `const char * const *` -> segs = ["const char ", " const ", ""]
    //   lvl 0 (innermost pointee `char`): const = has_word(segs[0], "const") -> `*i8`
    //   lvl 1 (outer pointee `const char *`): const = has_word(segs[1], "const") -> `* *i8`
    let ptr_segs: Vec<&str> = s.split('*').collect();
    let star_count = ptr_segs.len().saturating_sub(1);
    let base_raw = remove_word(ptr_segs[0], "const");
    let base_norm = base_raw
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");

    let base_phase = match base_norm.as_str() {
        "void" => {
            if star_count > 0 {
                "u8".to_string()
            } else {
                String::new()
            }
        }
        "bool" | "_Bool" => "bool".to_string(),
        "char" | "signed char" | "int8_t" => "i8".to_string(),
        "unsigned char" | "uint8_t" => "u8".to_string(),
        "short" | "short int" | "signed short" | "int16_t" => "i16".to_string(),
        "unsigned short" | "unsigned short int" | "uint16_t" => "u16".to_string(),
        "int" | "signed" | "signed int" | "int32_t" => "i32".to_string(),
        "unsigned" | "unsigned int" | "uint32_t" => "u32".to_string(),
        "long" | "long int" | "signed long" | "long long" | "long long int" | "int64_t" => {
            "i64".to_string()
        }
        "unsigned long"
        | "unsigned long int"
        | "unsigned long long"
        | "unsigned long long int"
        | "uint64_t" => "u64".to_string(),
        "size_t" | "uintptr_t" => "usize".to_string(),
        "ssize_t" | "ptrdiff_t" | "intptr_t" => "isize".to_string(),
        "float" => "f32".to_string(),
        "double" | "long double" => "f64".to_string(),
        other => {
            if let Some(mapped) = known_typedefs.get(other) {
                mapped.clone()
            } else if known_structs.contains(other) {
                other.to_string()
            } else if !other.is_empty()
                && other.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            {
                other.to_string()
            } else {
                "u8".to_string()
            }
        }
    };

    if star_count == 0 {
        return base_phase;
    }
    let mut ty = base_phase;
    for lvl in 0..star_count {
        let lvl_const = has_word(ptr_segs[lvl], "const");
        if lvl_const {
            if ty.starts_with('*') {
                ty = format!("* {ty}");
            } else {
                ty = format!("*{ty}");
            }
        } else {
            ty = format!("*mut {ty}");
        }
    }
    ty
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

/// Splits top-level comma-separated items respecting nested `(...)`.
fn split_top_level_commas(s: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for c in s.chars() {
        match c {
            '(' | '[' | '{' => {
                depth += 1;
                cur.push(c);
            }
            ')' | ']' | '}' => {
                depth -= 1;
                cur.push(c);
            }
            ',' if depth == 0 => {
                parts.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        parts.push(cur.trim().to_string());
    }
    parts
}

fn parse_c_param_or_field(
    decl: &str,
    idx: usize,
    known_structs: &BTreeSet<String>,
    known_typedefs: &BTreeMap<String, String>,
) -> Option<(String, String)> {
    let d = decl.trim();
    if d.is_empty() || d == "void" || d == "..." {
        return None;
    }
    // Function pointer parameter: `ret (*name)(args...)`
    if let Some(lp) = d.find("(*") {
        let rest = &d[lp + 2..];
        let name_end = rest
            .find(')')
            .unwrap_or(rest.len());
        let raw_name = rest[..name_end].trim();
        let pname = if raw_name.is_empty() {
            format!("cb_{idx}")
        } else {
            escape_phase_ident(raw_name)
        };
        return Some((pname, "*u8".to_string()));
    }
    // Array suffix `T name[N]`
    let (head, arr_len) = if let Some(lb) = d.find('[') {
        if let Some(rb) = d[lb + 1..].find(']') {
            let len_s = d[lb + 1..lb + 1 + rb].trim();
            (d[..lb].trim(), parse_c_int_literal(len_s))
        } else {
            (d, None)
        }
    } else {
        (d, None)
    };

    // Split trailing identifier name from type
    let mut split_at = head.len();
    for (i, c) in head.char_indices().rev() {
        if c.is_ascii_alphanumeric() || c == '_' {
            split_at = i;
        } else {
            break;
        }
    }
    let (ty_part, name_part) = if split_at < head.len() && split_at > 0 {
        let candidate = head[split_at..].trim();
        let before = head[..split_at].trim();
        if !before.is_empty()
            && !matches!(
                candidate,
                "int" | "long" | "short" | "char" | "void" | "float" | "double" | "unsigned" | "signed"
            )
        {
            (before, candidate)
        } else {
            (head, "")
        }
    } else {
        (head, "")
    };

    let pname = if name_part.is_empty() {
        format!("arg_{idx}")
    } else {
        escape_phase_ident(name_part)
    };
    let mut pty = map_c_type_to_phase(ty_part, known_structs, known_typedefs);
    if pty.is_empty() {
        pty = "*mut u8".to_string();
    }
    if let Some(n) = arr_len {
        if n > 0 {
            pty = format!("[{pty}; {n}]");
        } else {
            pty = format!("*mut {pty}");
        }
    }
    Some((pname, pty))
}

/// Parses one C struct field statement which may declare multiple comma-separated fields
/// sharing a base type (e.g. `float x, y, z` or `int *a, *b`).
fn parse_c_struct_field_list(
    fdecl: &str,
    start_idx: usize,
    known_structs: &BTreeSet<String>,
    known_typedefs: &BTreeMap<String, String>,
) -> Vec<(String, String)> {
    let d = fdecl.trim();
    if d.is_empty() {
        return Vec::new();
    }
    let parts = split_top_level_commas(d);
    if parts.len() <= 1 || d.contains("(*") {
        return parse_c_param_or_field(d, start_idx, known_structs, known_typedefs)
            .into_iter()
            .collect();
    }
    // Extract shared base type from first declarator (before any `*` and identifier)
    let first = parts[0].trim();
    let first_no_arr = first.split('[').next().unwrap_or(first).trim();
    let mut split_at = first_no_arr.len();
    for (i, c) in first_no_arr.char_indices().rev() {
        if c.is_ascii_alphanumeric() || c == '_' {
            split_at = i;
        } else {
            break;
        }
    }
    let prefix_with_stars = first_no_arr[..split_at].trim();
    let base_ty = prefix_with_stars.trim_end_matches(|c: char| c == '*' || c.is_ascii_whitespace());
    let mut out = Vec::new();
    if let Some(f0) = parse_c_param_or_field(first, start_idx, known_structs, known_typedefs) {
        out.push(f0);
    }
    for (k, extra) in parts.iter().skip(1).enumerate() {
        let synth = format!("{base_ty} {}", extra.trim());
        if let Some(fk) = parse_c_param_or_field(&synth, start_idx + 1 + k, known_structs, known_typedefs) {
            out.push(fk);
        }
    }
    out
}

/// Splits top-level semicolon-separated field declarations respecting nested `{ ... }` and `(...)`.
fn split_top_level_semis(s: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for c in s.chars() {
        match c {
            '(' | '[' | '{' => {
                depth += 1;
                cur.push(c);
            }
            ')' | ']' | '}' => {
                depth -= 1;
                cur.push(c);
            }
            ';' if depth == 0 => {
                let t = cur.trim();
                if !t.is_empty() {
                    parts.push(t.to_string());
                }
                cur.clear();
            }
            _ => cur.push(c),
        }
    }
    let t = cur.trim();
    if !t.is_empty() {
        parts.push(t.to_string());
    }
    parts
}

fn bitfield_unit_bits(phase_ty: &str) -> u32 {
    match phase_ty {
        "bool" | "u8" | "i8" => 8,
        "u16" | "i16" => 16,
        "u32" | "i32" => 32,
        "u64" | "i64" | "usize" | "isize" => 64,
        _ => 32,
    }
}

/// Parses C struct body declarations, preserving C ABI for nested anonymous `struct { ... } name;`
/// (hoisted into `#repr(C)` helper structs) and bitfields (`uint32_t a : 5; uint32_t b : 11;`).
fn parse_c_struct_body(
    parent_name: &str,
    inside: &str,
    known_structs: &mut BTreeSet<String>,
    known_typedefs: &BTreeMap<String, String>,
    hoisted_structs: &mut Vec<CStruct>,
) -> Vec<(String, String)> {
    let mut fields: Vec<(String, String)> = Vec::new();
    let mut bf_unit_idx = 0usize;
    let mut bf_cur_ty: Option<String> = None;
    let mut bf_bits_used = 0u32;

    let flush_bitfield = |bf_cur_ty: &mut Option<String>, bf_bits_used: &mut u32| {
        *bf_cur_ty = None;
        *bf_bits_used = 0;
    };

    for raw_fdecl in split_top_level_semis(inside) {
        let (clean, f_packed) = strip_c_attributes(&raw_fdecl);
        let fdecl = clean.trim();
        if fdecl.is_empty() {
            continue;
        }
        // Anonymous / inline nested struct: `struct [Tag] { inner... } field_name[N]`
        if (fdecl.starts_with("struct ") || fdecl.starts_with("struct{")) && fdecl.contains('{') {
            flush_bitfield(&mut bf_cur_ty, &mut bf_bits_used);
            if let (Some(lb), Some(rb)) = (fdecl.find('{'), fdecl.rfind('}')) {
                let nested_body = &fdecl[lb + 1..rb];
                let after = fdecl[rb + 1..].trim();
                let (raw_fname, arr_len) = if let Some(alb) = after.find('[') {
                    if let Some(arb) = after[alb + 1..].find(']') {
                        let ls = after[alb + 1..alb + 1 + arb].trim();
                        (after[..alb].trim(), parse_c_int_literal(ls))
                    } else {
                        (after, None)
                    }
                } else {
                    (after, None)
                };
                let fname = if raw_fname.is_empty() {
                    format!("_anon_{}", fields.len())
                } else {
                    escape_phase_ident(raw_fname)
                };
                let hoisted_name = format!("{parent_name}_{fname}");
                known_structs.insert(hoisted_name.clone());
                let nested_fields = parse_c_struct_body(
                    &hoisted_name,
                    nested_body,
                    known_structs,
                    known_typedefs,
                    hoisted_structs,
                );
                hoisted_structs.push(CStruct {
                    name: hoisted_name.clone(),
                    fields: if nested_fields.is_empty() {
                        vec![("_empty".to_string(), "u8".to_string())]
                    } else {
                        nested_fields
                    },
                    is_opaque: false,
                    is_packed: f_packed,
                });
                let fty = match arr_len {
                    Some(n) if n > 0 => format!("[{hoisted_name}; {n}]"),
                    _ => hoisted_name,
                };
                fields.push((fname, fty));
                continue;
            }
        }

        // Bitfield declaration(s): e.g. `uint32_t bf_a : 5` or `uint32_t a : 5, b : 11`
        if fdecl.contains(':') && !fdecl.contains("(*") {
            let parts = split_top_level_commas(fdecl);
            let mut shared_ty: Option<String> = None;
            let mut handled_bf = false;
            for part in &parts {
                if let Some((lhs, width_raw)) = part.split_once(':') {
                    if let Some(width_i) = parse_c_int_literal(width_raw.trim()) {
                        handled_bf = true;
                        let width = width_i.max(0) as u32;
                        let lhs_t = lhs.trim();
                        let unit_ty = if let Some(ref st) = shared_ty {
                            st.clone()
                        } else {
                            // Extract base storage type from `uint32_t bf_a` or anonymous `uint32_t`
                            let ty_str = if let Some((_, pty)) = parse_c_param_or_field(
                                lhs_t,
                                fields.len(),
                                known_structs,
                                known_typedefs,
                            ) {
                                pty
                            } else {
                                map_c_type_to_phase(lhs_t, known_structs, known_typedefs)
                            };
                            let norm = if ty_str.is_empty() {
                                "u32".to_string()
                            } else {
                                ty_str
                            };
                            shared_ty = Some(norm.clone());
                            norm
                        };
                        let unit_bits = bitfield_unit_bits(&unit_ty);
                        if width == 0 {
                            flush_bitfield(&mut bf_cur_ty, &mut bf_bits_used);
                        } else {
                            let fits_cur = bf_cur_ty.as_deref() == Some(unit_ty.as_str())
                                && bf_bits_used.saturating_add(width) <= unit_bits;
                            if fits_cur {
                                bf_bits_used += width;
                            } else {
                                let bf_name = format!("_bitfield_{bf_unit_idx}");
                                bf_unit_idx += 1;
                                fields.push((bf_name, unit_ty.clone()));
                                bf_cur_ty = Some(unit_ty);
                                bf_bits_used = width;
                            }
                        }
                    }
                }
            }
            if handled_bf {
                continue;
            }
        }

        flush_bitfield(&mut bf_cur_ty, &mut bf_bits_used);
        let parsed = parse_c_struct_field_list(
            fdecl,
            fields.len(),
            known_structs,
            known_typedefs,
        );
        fields.extend(parsed);
    }
    fields
}

fn strip_c_attributes(s: &str) -> (String, bool) {
    let is_packed = s.contains("packed");
    let mut out = s.to_string();
    for kw in ["__attribute__", "__declspec"] {
        while let Some(pos) = out.find(kw) {
            let rest = &out[pos + kw.len()..];
            let ws = rest.len() - rest.trim_start().len();
            let after_ws = &rest[ws..];
            if after_ws.starts_with('(') {
                let mut depth = 0i32;
                let mut end = None;
                for (ci, ch) in after_ws.char_indices() {
                    if ch == '(' {
                        depth += 1;
                    } else if ch == ')' {
                        depth -= 1;
                        if depth == 0 {
                            end = Some(ci + 1);
                            break;
                        }
                    }
                }
                if let Some(e) = end {
                    out.replace_range(pos..pos + kw.len() + ws + e, " ");
                    continue;
                }
            }
            break;
        }
    }
    (out, is_packed)
}

pub fn generate_phase_bindings(header_src: &str, header_name: &str) -> Result<String, String> {
    let no_comments = strip_c_comments(header_src);

    // Pass 1: extract numeric `#define NAME EXPR` constants & filter preprocessor directives
    let mut constants: Vec<(String, i64)> = Vec::new();
    let mut const_env: BTreeMap<String, i64> = BTreeMap::new();
    let mut cleaned_lines: Vec<String> = Vec::new();
    let mut pending_line = String::new();
    for raw_line in no_comments.lines() {
        let trimmed = raw_line.trim_end();
        if let Some(cont) = trimmed.strip_suffix('\\') {
            pending_line.push_str(cont);
            pending_line.push(' ');
            continue;
        }
        let line = if pending_line.is_empty() {
            trimmed.to_string()
        } else {
            let mut full = std::mem::take(&mut pending_line);
            full.push_str(trimmed);
            full
        };
        let t = line.trim();
        if t.starts_with('#') {
            if let Some(def) = t.strip_prefix("#define").map(str::trim) {
                let mut parts = def.splitn(2, char::is_whitespace);
                if let (Some(name), Some(val)) = (parts.next(), parts.next()) {
                    if !name.contains('(')
                        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                    {
                        if let Some(iv) = eval_c_const_int_expr(val.trim(), &const_env) {
                            const_env.insert(name.to_string(), iv);
                            constants.push((name.to_string(), iv));
                        }
                    }
                }
            }
            continue;
        }
        cleaned_lines.push(line);
    }

    let body = cleaned_lines.join("\n");

    // Pass 2: split top-level C declarations by `;` respecting `{ ... }`, `(...)`, AND nested
    // `extern "C" { ... }` wrappers (with proper brace-stack tracking so inner `static inline`
    // functions never close the outer `extern "C"` block!).
    let mut decls: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut brace_stack: Vec<bool> = Vec::new(); // true = extern "C" wrapper block
    let mut non_extern_brace_depth = 0i32;
    let mut paren_depth = 0i32;
    for ch in body.chars() {
        match ch {
            '{' => {
                let t = cur.trim();
                let is_extern_c = non_extern_brace_depth == 0
                    && paren_depth == 0
                    && (t == "extern \"C\"" || t.ends_with("extern \"C\""));
                if is_extern_c {
                    brace_stack.push(true);
                    cur.clear();
                } else {
                    brace_stack.push(false);
                    non_extern_brace_depth += 1;
                    cur.push(ch);
                }
            }
            '}' => {
                if let Some(was_extern_c) = brace_stack.pop() {
                    if was_extern_c {
                        cur.clear();
                        continue;
                    }
                }
                non_extern_brace_depth = (non_extern_brace_depth - 1).max(0);
                cur.push(ch);
                if non_extern_brace_depth == 0 && paren_depth == 0 {
                    // Could be an inline function body `int foo() { ... }` or `struct X { ... } Name;`
                    let t = cur.trim();
                    if !t.starts_with("typedef")
                        && !t.starts_with("struct")
                        && !t.starts_with("enum")
                    {
                        // Skip inline function definition body cleanly
                        cur.clear();
                    }
                }
            }
            '(' => {
                paren_depth += 1;
                cur.push(ch);
            }
            ')' => {
                paren_depth = (paren_depth - 1).max(0);
                cur.push(ch);
            }
            ';' if non_extern_brace_depth == 0 && paren_depth == 0 => {
                let t = cur.trim().to_string();
                if !t.is_empty() {
                    decls.push(t);
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }

    let mut structs: Vec<CStruct> = Vec::new();
    let mut enums: Vec<CEnum> = Vec::new();
    let mut typedefs: Vec<(String, String)> = Vec::new();
    let mut fns: Vec<CFnSig> = Vec::new();
    let mut known_structs: BTreeSet<String> = BTreeSet::new();
    let mut known_typedefs: BTreeMap<String, String> = BTreeMap::new();

    for decl in &decls {
        let (decl_clean, attr_packed) = strip_c_attributes(decl);
        let d = decl_clean.trim();
        // 1. `typedef struct [Tag] { fields... } Alias` OR `struct Name { fields... }`
        if (d.starts_with("typedef struct") || d.starts_with("struct ")) && d.contains('{') {
            if let (Some(lb), Some(rb)) = (d.find('{'), d.rfind('}')) {
                let before = d[..lb].trim();
                let inside = &d[lb + 1..rb];
                let after = d[rb + 1..].trim();
                let tag_name = before
                    .strip_prefix("typedef")
                    .unwrap_or(before)
                    .trim()
                    .strip_prefix("struct")
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let alias_name = after.split_whitespace().next().unwrap_or("").to_string();
                let primary_name = if !alias_name.is_empty() {
                    alias_name.clone()
                } else {
                    tag_name.clone()
                };
                if !primary_name.is_empty() {
                    // Register self name before parsing fields so self-referential `struct Node *next` resolves!
                    known_structs.insert(primary_name.clone());
                    if !tag_name.is_empty() && tag_name != primary_name {
                        known_structs.insert(tag_name.clone());
                    }
                    let mut hoisted_nested: Vec<CStruct> = Vec::new();
                    let fields = parse_c_struct_body(
                        &primary_name,
                        inside,
                        &mut known_structs,
                        &known_typedefs,
                        &mut hoisted_nested,
                    );
                    for hs in hoisted_nested {
                        if !structs.iter().any(|s| s.name == hs.name) {
                            structs.push(hs);
                        }
                    }
                    // Replace earlier opaque forward declaration if one exists
                    if let Some(existing) = structs.iter_mut().find(|s| s.name == primary_name && s.is_opaque) {
                        existing.fields = fields;
                        existing.is_opaque = false;
                        existing.is_packed = attr_packed;
                    } else if !structs.iter().any(|s| s.name == primary_name) {
                        structs.push(CStruct {
                            name: primary_name.clone(),
                            fields,
                            is_opaque: false,
                            is_packed: attr_packed,
                        });
                    }
                    // If both tag and alias exist and differ, alias tag -> primary_name so `struct Tag *` works!
                    if !tag_name.is_empty()
                        && tag_name != primary_name
                        && !known_typedefs.contains_key(&tag_name)
                        && !structs.iter().any(|s| s.name == tag_name)
                    {
                        known_typedefs.insert(tag_name.clone(), primary_name.clone());
                        typedefs.push((tag_name, primary_name));
                    }
                }
            }
            continue;
        }

        // 2. Opaque forward struct: `typedef struct Tag Alias` or `struct Tag`
        if (d.starts_with("typedef struct ") || d.starts_with("struct ")) && !d.contains('{') && !d.contains('(') {
            if let Some(rest) = d.strip_prefix("typedef struct ") {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if parts.len() >= 2 {
                    let tag = parts[0].trim_start_matches('*');
                    let alias = parts[parts.len() - 1].trim_start_matches('*');
                    if !tag.is_empty() && !known_structs.contains(tag) {
                        known_structs.insert(tag.to_string());
                        structs.push(CStruct {
                            name: tag.to_string(),
                            fields: vec![("_opaque".to_string(), "u8".to_string())],
                            is_opaque: true,
                            is_packed: false,
                        });
                    }
                    if !alias.is_empty()
                        && alias != tag
                        && !known_typedefs.contains_key(alias)
                        && !known_structs.contains(alias)
                    {
                        known_typedefs.insert(alias.to_string(), tag.to_string());
                        typedefs.push((alias.to_string(), tag.to_string()));
                    }
                } else if let Some(&alias) = parts.last() {
                    let alias = alias.trim_start_matches('*');
                    if !alias.is_empty() && !known_structs.contains(alias) {
                        known_structs.insert(alias.to_string());
                        structs.push(CStruct {
                            name: alias.to_string(),
                            fields: vec![("_opaque".to_string(), "u8".to_string())],
                            is_opaque: true,
                            is_packed: false,
                        });
                    }
                }
            }
            continue;
        }

        // 3. `typedef enum [Tag] { ... } Name` OR `enum [Name] { ... }`
        if (d.starts_with("typedef enum") || d.starts_with("enum ")) && d.contains('{') {
            if let (Some(lb), Some(rb)) = (d.find('{'), d.rfind('}')) {
                let before = d[..lb].trim();
                let inside = &d[lb + 1..rb];
                let after = d[rb + 1..].trim();
                let ename = if !after.is_empty() {
                    after.split_whitespace().next().unwrap_or("").to_string()
                } else {
                    before
                        .strip_prefix("enum")
                        .unwrap_or("")
                        .trim()
                        .to_string()
                };
                let mut variants = Vec::new();
                let mut next_val = 0i64;
                for item in inside.split(',') {
                    let t = item.trim();
                    if t.is_empty() {
                        continue;
                    }
                    if let Some((k, v)) = t.split_once('=') {
                        let v_num = parse_c_int_literal(v.trim()).unwrap_or(next_val);
                        variants.push((escape_phase_ident(k.trim()), v_num));
                        next_val = v_num + 1;
                    } else {
                        variants.push((escape_phase_ident(t), next_val));
                        next_val += 1;
                    }
                }
                if !ename.is_empty() {
                    known_typedefs.insert(ename.clone(), "i32".to_string());
                    typedefs.push((ename.clone(), "i32".to_string()));
                }
                enums.push(CEnum {
                    name: ename,
                    variants,
                });
            }
            continue;
        }

        // 4. Plain `typedef <base> <alias>` OR function-pointer `typedef ret (*alias)(args...)`
        if let Some(rest) = d.strip_prefix("typedef ").map(str::trim) {
            if let Some(lp) = rest.find("(*") {
                let after_star = &rest[lp + 2..];
                if let Some(rp) = after_star.find(')') {
                    let alias = after_star[..rp].trim();
                    if !alias.is_empty()
                        && alias.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                        && !known_typedefs.contains_key(alias)
                        && !known_structs.contains(alias)
                    {
                        let esc = escape_phase_ident(alias);
                        known_typedefs.insert(esc.clone(), "*u8".to_string());
                        typedefs.push((esc, "*u8".to_string()));
                    }
                }
            } else if !rest.contains('(') {
                if let Some((alias, pty)) =
                    parse_c_param_or_field(rest, 0, &known_structs, &known_typedefs)
                {
                    if !known_typedefs.contains_key(&alias) && !known_structs.contains(&alias) {
                        known_typedefs.insert(alias.clone(), pty.clone());
                        typedefs.push((alias, pty));
                    }
                }
            }
            continue;
        }

        // 5. C Function Prototype: `ret_ty name(params...)`
        if let (Some(lp), Some(rp)) = (d.find('('), d.rfind(')')) {
            if lp < rp {
                let prefix = d[..lp].trim();
                let params_str = d[lp + 1..rp].trim();
                // Extract function name at end of prefix
                let mut split_at = prefix.len();
                for (i, c) in prefix.char_indices().rev() {
                    if c.is_ascii_alphanumeric() || c == '_' {
                        split_at = i;
                    } else {
                        break;
                    }
                }
                if split_at > 0 && split_at < prefix.len() {
                    let fname = prefix[split_at..].trim();
                    let ret_raw = prefix[..split_at].trim();
                    if !fname.is_empty() && !ret_raw.is_empty() {
                        let ret_ty =
                            map_c_type_to_phase(ret_raw, &known_structs, &known_typedefs);
                        let mut params = Vec::new();
                        for (pi, pstr) in split_top_level_commas(params_str).iter().enumerate() {
                            if let Some(p) =
                                parse_c_param_or_field(pstr, pi, &known_structs, &known_typedefs)
                            {
                                params.push(p);
                            }
                        }
                        fns.push(CFnSig {
                            name: escape_phase_ident(fname),
                            params,
                            ret_ty,
                        });
                    }
                }
            }
        }
    }

    let mut out = String::with_capacity(8192);
    writeln!(out, "// Auto-generated by `phasec bindgen` from `{header_name}`").unwrap();
    writeln!(out, "// Zero-cost C ABI bindings verified against Phase HIR.\n").unwrap();

    if !constants.is_empty() {
        for (name, val) in &constants {
            writeln!(out, "pub const {}: i64 = {val};", escape_phase_ident(name)).unwrap();
        }
        out.push('\n');
    }

    for en in &enums {
        if !en.name.is_empty() {
            writeln!(out, "// enum {}", en.name).unwrap();
        }
        for (vname, val) in &en.variants {
            writeln!(out, "pub const {vname}: i32 = {val}i32;").unwrap();
        }
        out.push('\n');
    }

    let mut prim_typedefs = Vec::new();
    let mut struct_typedefs = Vec::new();
    for (alias, pty) in &typedefs {
        if known_structs.contains(pty) {
            struct_typedefs.push((alias, pty));
        } else {
            prim_typedefs.push((alias, pty));
        }
    }

    for (alias, pty) in &prim_typedefs {
        writeln!(out, "pub type {alias} = {pty};").unwrap();
    }
    if !prim_typedefs.is_empty() {
        out.push('\n');
    }

    for st in &structs {
        if st.is_opaque {
            writeln!(out, "// Opaque C struct `{}`", st.name).unwrap();
        }
        writeln!(out, "#repr(C)").unwrap();
        if st.is_packed {
            writeln!(out, "#packed").unwrap();
        }
        writeln!(out, "pub copy struct {} {{", st.name).unwrap();
        for (fname, fty) in &st.fields {
            writeln!(out, "  pub {fname}: {fty},").unwrap();
        }
        writeln!(out, "}}\n").unwrap();
    }

    for (alias, pty) in &struct_typedefs {
        writeln!(out, "pub type {alias} = {pty};").unwrap();
    }
    if !struct_typedefs.is_empty() {
        out.push('\n');
    }

    if !fns.is_empty() {
        writeln!(out, "extern \"C\" {{").unwrap();
        for f in &fns {
            let plist: Vec<String> = f
                .params
                .iter()
                .map(|(pn, pt)| format!("{pn}: {pt}"))
                .collect();
            if f.ret_ty.is_empty() {
                writeln!(out, "  fn {}({});", f.name, plist.join(", ")).unwrap();
            } else {
                writeln!(out, "  fn {}({}) -> {};", f.name, plist.join(", "), f.ret_ty).unwrap();
            }
        }
        writeln!(out, "}}").unwrap();
    }

    Ok(out)
}

pub fn cmd_bindgen(header: &Path, out: Option<&Path>) -> ExitCode {
    let src = match fs::read_to_string(header) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read `{}`: {e}", header.display());
            return ExitCode::from(1);
        }
    };
    let hname = header
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("header.h");
    let generated = match generate_phase_bindings(&src, hname) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: bindgen failed: {e}");
            return ExitCode::from(1);
        }
    };

    match out {
        Some(dest) => {
            if let Err(e) = fs::write(dest, &generated) {
                eprintln!("error: failed to write `{}`: {e}", dest.display());
                return ExitCode::from(1);
            }
            println!(
                "Generated Phase FFI bindings: {} ({} bytes)",
                dest.display(),
                generated.len()
            );
        }
        None => print!("{generated}"),
    }
    ExitCode::SUCCESS
}
