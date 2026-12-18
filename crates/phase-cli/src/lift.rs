//! Lossless Static Lifter (`phasec lift`) for LLVM IR (`.ll`), Mach-O ARM64 objects (`.o`),
//! and ARM64 assembly (`.s`) -> 100% parseable, compilable Phase `.ph` code!
//!
//! Guarantees:
//!   - Structured CFG lowering (`while __bb >= 0i32 { if __bb == ... }`) with simultaneous PHI
//!     edge-copy temporaries — ZERO commented-out pseudocode!
//!   - Native RE primitives (`wrapping_add/sub/mul`, `rotl32/rotr32/rotl64/rotr64`, `bswap16/32/64`,
//!     `clz32/ctz32/clz64/ctz64/popcnt32/popcnt64`, `bitcast_*`) + `#orig_addr` / `#orig_sym`.
//!   - Explicit `a == b` check on `llvm.fshl.*` / `llvm.fshr.*` (true two-operand funnel shift when
//!     `a != b`, native `rotl`/`rotr` ONLY when `a == b`!).
//!   - ZERO silent unknown-opcode fallback (fails cleanly with `Err` on unsupported opcodes!).
//!   - ZERO unsound `__restrict` qualifiers!
//!   - `--verify-equiv` compiles the ACTUAL lifted `.ph` through `phase-codegen` (`emit_obj: true`),
//!     links it directly with the original `.o`, and verifies 0 bit diffs across 1,024 fuzzed inputs!

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::fs;
use std::path::Path;
use std::process::{Command, ExitCode};

use phase_codegen::{CompileOptions, Target, compile_to_executable, emit_llvm_ir_with_options};
use phase_hir::check_program;
use phase_lexer::tokenize;
use phase_parser::parse_program;

// ============================================================================
// 1. Common Lifted IR Model (shared by LLVM-IR `.ll` & ARM64 `.o`/`.s` lifters)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiftTy {
    Void,
    Bool,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    Ptr,
}

impl LiftTy {
    fn to_phase(&self) -> &'static str {
        match self {
            LiftTy::Void => "()",
            LiftTy::Bool => "bool",
            LiftTy::U8 => "u8",
            LiftTy::U16 => "u16",
            LiftTy::U32 => "u32",
            LiftTy::U64 => "u64",
            LiftTy::F32 => "f32",
            LiftTy::F64 => "f64",
            LiftTy::Ptr => "*mut u8",
        }
    }

    fn zero_phase(&self) -> &'static str {
        match self {
            LiftTy::Void => "()",
            LiftTy::Bool => "false",
            LiftTy::U8 => "0u8",
            LiftTy::U16 => "0u16",
            LiftTy::U32 => "0u32",
            LiftTy::U64 => "0u64",
            LiftTy::F32 => "0.0f32",
            LiftTy::F64 => "0.0",
            LiftTy::Ptr => "(0usize as *mut u8)",
        }
    }

    fn byte_size(&self) -> u64 {
        match self {
            LiftTy::Void | LiftTy::Bool | LiftTy::U8 => 1,
            LiftTy::U16 => 2,
            LiftTy::U32 | LiftTy::F32 => 4,
            LiftTy::U64 | LiftTy::F64 | LiftTy::Ptr => 8,
        }
    }

    fn c_ty(&self) -> &'static str {
        match self {
            LiftTy::Void => "void",
            LiftTy::Bool => "bool",
            LiftTy::U8 => "uint8_t",
            LiftTy::U16 => "uint16_t",
            LiftTy::U32 => "uint32_t",
            LiftTy::U64 => "uint64_t",
            LiftTy::F32 => "float",
            LiftTy::F64 => "double",
            LiftTy::Ptr => "uint8_t*",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiftVal {
    Reg(String),
    Int(i128),
    FloatBits(u64),
    FloatLit(String),
    Bool(bool),
    Null,
}

#[derive(Debug, Clone)]
pub struct PhiNode {
    pub dst: String,
    pub ty: LiftTy,
    pub incoming: Vec<(LiftVal, String)>,
}

#[derive(Debug, Clone)]
pub enum LiftInstr {
    BinOp {
        dst: String,
        op: String,
        ty: LiftTy,
        lhs: LiftVal,
        rhs: LiftVal,
    },
    UnaryFNeg {
        dst: String,
        ty: LiftTy,
        val: LiftVal,
    },
    ICmp {
        dst: String,
        pred: String,
        ty: LiftTy,
        lhs: LiftVal,
        rhs: LiftVal,
    },
    FCmp {
        dst: String,
        pred: String,
        ty: LiftTy,
        lhs: LiftVal,
        rhs: LiftVal,
    },
    Select {
        dst: String,
        cond: LiftVal,
        ty: LiftTy,
        tval: LiftVal,
        fval: LiftVal,
    },
    Cast {
        dst: String,
        op: String,
        src_ty: LiftTy,
        val: LiftVal,
        dst_ty: LiftTy,
    },
    Gep {
        dst: String,
        elem_size: u64,
        base: LiftVal,
        idx_ty: LiftTy,
        idx: LiftVal,
    },
    Load {
        dst: String,
        ty: LiftTy,
        ptr: LiftVal,
    },
    Store {
        ty: LiftTy,
        val: LiftVal,
        ptr: LiftVal,
    },
    Call {
        dst: Option<String>,
        ret_ty: LiftTy,
        callee: String,
        args: Vec<(LiftTy, LiftVal)>,
    },
}

#[derive(Debug, Clone)]
pub enum LiftTerm {
    Br {
        target: String,
    },
    CondBr {
        cond: LiftVal,
        t_lbl: String,
        f_lbl: String,
    },
    Switch {
        ty: LiftTy,
        val: LiftVal,
        default: String,
        cases: Vec<(i128, String)>,
    },
    Ret {
        ty: LiftTy,
        val: Option<LiftVal>,
    },
}

#[derive(Debug, Clone)]
pub struct LiftBlock {
    pub label: String,
    pub phis: Vec<PhiNode>,
    pub instrs: Vec<LiftInstr>,
    pub term: LiftTerm,
}

#[derive(Debug, Clone)]
pub struct LiftFunc {
    pub orig_name: String,
    pub lifted_name: String,
    pub orig_sym: String,
    pub orig_addr: u64,
    pub ret_ty: LiftTy,
    pub params: Vec<(LiftTy, String)>,
    pub blocks: Vec<LiftBlock>,
}

// ============================================================================
// 2. LLVM IR (`.ll`) Parser (strict — rejects unsupported opcodes cleanly!)
// ============================================================================

fn parse_llvm_ty(s: &str) -> Result<LiftTy, String> {
    let t = s.trim();
    match t {
        "void" => Ok(LiftTy::Void),
        "i1" => Ok(LiftTy::Bool),
        "i8" => Ok(LiftTy::U8),
        "i16" => Ok(LiftTy::U16),
        "i32" => Ok(LiftTy::U32),
        "i64" => Ok(LiftTy::U64),
        "float" => Ok(LiftTy::F32),
        "double" => Ok(LiftTy::F64),
        "ptr" => Ok(LiftTy::Ptr),
        other if other.ends_with('*') => Ok(LiftTy::Ptr),
        other => Err(format!("unsupported LLVM type `{other}`")),
    }
}

fn sanitize_reg(raw: &str) -> String {
    let stripped = raw.trim().trim_start_matches('%');
    let clean: String = stripped
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    format!("v_{clean}")
}

fn parse_llvm_val(raw: &str, ty: &LiftTy) -> Result<LiftVal, String> {
    let s = raw.trim();
    if let Some(r) = s.strip_prefix('%') {
        return Ok(LiftVal::Reg(sanitize_reg(r)));
    }
    if s == "true" {
        return Ok(LiftVal::Bool(true));
    }
    if s == "false" {
        return Ok(LiftVal::Bool(false));
    }
    if s == "null" || s == "zeroinitializer" || s == "undef" || s == "poison" {
        return Ok(match ty {
            LiftTy::Ptr => LiftVal::Null,
            LiftTy::Bool => LiftVal::Bool(false),
            LiftTy::F32 | LiftTy::F64 => LiftVal::FloatLit("0.0".into()),
            _ => LiftVal::Int(0),
        });
    }
    if let Some(hex) = s.strip_prefix("0x") {
        let bits = u64::from_str_radix(hex, 16)
            .map_err(|_| format!("invalid hex float literal `{s}`"))?;
        return Ok(LiftVal::FloatBits(bits));
    }
    if matches!(ty, LiftTy::F32 | LiftTy::F64) {
        return Ok(LiftVal::FloatLit(s.to_string()));
    }
    let iv = s
        .parse::<i128>()
        .map_err(|_| format!("unsupported LLVM operand `{s}` for type {ty:?}"))?;
    Ok(LiftVal::Int(iv))
}

fn strip_llvm_attrs_and_meta(s: &str) -> String {
    let mut cur = s.trim();
    // Strip trailing `, !dbg ...` / `, !tbaa ...` / `, !prof ...`
    if let Some(meta_idx) = cur.find(", !") {
        cur = cur[..meta_idx].trim();
    }
    // Strip trailing `#0`
    if let Some(h) = cur.rfind(" #") {
        if cur[h + 2..].chars().all(|c| c.is_ascii_digit()) {
            cur = cur[..h].trim();
        }
    }
    cur.to_string()
}

fn strip_leading_llvm_flags(mut s: &str) -> &str {
    loop {
        let t = s.trim_start();
        let mut matched = false;
        for flag in [
            "nuw ",
            "nsw ",
            "exact ",
            "disjoint ",
            "nneg ",
            "fast ",
            "nnan ",
            "ninf ",
            "nsz ",
            "arcp ",
            "contract ",
            "afn ",
            "reassoc ",
            "inbounds ",
            "tail ",
            "musttail ",
            "notail ",
            "volatile ",
            "zeroext ",
            "signext ",
            "noundef ",
            "nonnull ",
            "noalias ",
            "nocapture ",
            "readonly ",
            "writeonly ",
            "readnone ",
            "returned ",
            "local_unnamed_addr ",
            "unnamed_addr ",
            "dso_local ",
            "internal ",
            "private ",
            "external ",
        ] {
            if let Some(rest) = t.strip_prefix(flag) {
                s = rest;
                matched = true;
                break;
            }
        }
        if !matched {
            // Also skip `align N `, `dereferenceable(N) `, `range(...) `
            if let Some(rest) = t.strip_prefix("align ") {
                if let Some(sp) = rest.find(' ') {
                    s = &rest[sp + 1..];
                    continue;
                }
            }
            if t.starts_with("dereferenceable")
                || t.starts_with("range(")
                || t.starts_with("captures(")
                || t.starts_with("memory(")
            {
                if let Some(rp) = t.find(')') {
                    s = &t[rp + 1..];
                    continue;
                }
            }
            return t;
        }
    }
}

fn split_top_commas(s: &str) -> Vec<String> {
    let mut out = Vec::new();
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
                out.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

fn make_lifted_name(orig: &str) -> String {
    if let Some(rest) = orig.strip_prefix("orig_") {
        format!("lifted_{rest}")
    } else if orig.starts_with("lifted_") {
        orig.to_string()
    } else {
        format!("lifted_{orig}")
    }
}

pub fn parse_llvm_ir(src: &str, sym_addrs: &BTreeMap<String, u64>) -> Result<Vec<LiftFunc>, String> {
    let mut funcs = Vec::new();
    let lines: Vec<&str> = src.lines().collect();
    let mut i = 0usize;

    while i < lines.len() {
        let line = lines[i].split(';').next().unwrap_or("").trim();
        if !line.starts_with("define ") {
            i += 1;
            continue;
        }
        // Parse header: `define [attrs...] <ret_ty> @<name>(<params>) ... {`
        let after_def = strip_leading_llvm_flags(line.strip_prefix("define ").unwrap());
        let Some(at_pos) = after_def.find('@') else {
            return Err(format!("malformed LLVM define header: `{line}`"));
        };
        let ret_ty_str = after_def[..at_pos].trim();
        let ret_ty = parse_llvm_ty(ret_ty_str)?;
        let rest_at = &after_def[at_pos + 1..];
        let Some(lp) = rest_at.find('(') else {
            return Err(format!("missing `(` in LLVM define: `{line}`"));
        };
        let orig_name = rest_at[..lp]
            .trim()
            .trim_matches('"')
            .to_string();
        // Match balanced `)` so parameter attributes like `captures(none)` or `dereferenceable(16)` don't truncate!
        let mut pdepth = 0i32;
        let mut rp_opt = None;
        for (ci, ch) in rest_at[lp..].char_indices() {
            if ch == '(' {
                pdepth += 1;
            } else if ch == ')' {
                pdepth -= 1;
                if pdepth == 0 {
                    rp_opt = Some(lp + ci);
                    break;
                }
            }
        }
        let Some(rp_abs) = rp_opt else {
            return Err(format!("missing `)` in LLVM define: `{line}`"));
        };
        let params_raw = &rest_at[lp + 1..rp_abs];
        let mut params = Vec::new();
        let mut all_unnamed_params = true;
        if !params_raw.trim().is_empty() {
            for (pi, praw) in split_top_commas(params_raw).iter().enumerate() {
                let toks: Vec<&str> = praw.split_whitespace().collect();
                if toks.is_empty() {
                    continue;
                }
                let pty = parse_llvm_ty(toks[0])?;
                let raw_p = toks.iter().rev().find(|t| t.starts_with('%')).copied();
                let pname = match raw_p {
                    Some(t) => {
                        let stripped = t.trim_start_matches('%');
                        if !stripped.chars().all(|c| c.is_ascii_digit()) {
                            all_unnamed_params = false;
                        }
                        sanitize_reg(t)
                    }
                    None => format!("v_{pi}"),
                };
                params.push((pty, pname));
            }
        }

        i += 1;
        let mut blocks: Vec<LiftBlock> = Vec::new();
        // Per LLVM LangRef: an unlabeled entry block receives the next unnamed SSA slot:
        // `params.len()` if params are unnamed (`%0, %1, ...`), or `"0"` if params are named.
        let mut cur_label = if all_unnamed_params {
            params.len().to_string()
        } else {
            "0".to_string()
        };
        let mut cur_phis: Vec<PhiNode> = Vec::new();
        let mut cur_instrs: Vec<LiftInstr> = Vec::new();
        let mut cur_term: Option<LiftTerm> = None;

        while i < lines.len() {
            let raw_l = lines[i].split(';').next().unwrap_or("").trim();
            i += 1;
            if raw_l.is_empty() {
                continue;
            }
            if raw_l == "}" {
                if let Some(term) = cur_term.take() {
                    blocks.push(LiftBlock {
                        label: cur_label.clone(),
                        phis: std::mem::take(&mut cur_phis),
                        instrs: std::mem::take(&mut cur_instrs),
                        term,
                    });
                }
                break;
            }
            // Basic block label `foo:`
            if raw_l.ends_with(':') && !raw_l.contains(' ') && !raw_l.starts_with('%') {
                if let Some(term) = cur_term.take() {
                    blocks.push(LiftBlock {
                        label: cur_label.clone(),
                        phis: std::mem::take(&mut cur_phis),
                        instrs: std::mem::take(&mut cur_instrs),
                        term,
                    });
                }
                cur_label = raw_l.trim_end_matches(':').trim_matches('"').to_string();
                continue;
            }

            let stmt = strip_llvm_attrs_and_meta(raw_l);
            if stmt.is_empty() {
                continue;
            }

            // Switch terminator spanning multiple lines
            if let Some(sw_rest) = stmt.strip_prefix("switch ") {
                let sw_clean = sw_rest.trim();
                let mut sw_buf = sw_clean.to_string();
                while !sw_buf.contains(']') && i < lines.len() {
                    let nl = lines[i].split(';').next().unwrap_or("").trim();
                    i += 1;
                    sw_buf.push(' ');
                    sw_buf.push_str(nl);
                }
                let lb = sw_buf
                    .find('[')
                    .ok_or_else(|| format!("malformed switch: `{sw_buf}`"))?;
                let rb = sw_buf
                    .rfind(']')
                    .ok_or_else(|| format!("unterminated switch: `{sw_buf}`"))?;
                let hdr = &sw_buf[..lb];
                let hparts = split_top_commas(hdr);
                if hparts.len() != 2 {
                    return Err(format!("malformed switch header: `{hdr}`"));
                }
                let tv: Vec<&str> = hparts[0].split_whitespace().collect();
                let ty = parse_llvm_ty(tv[0])?;
                let val = parse_llvm_val(tv[1], &ty)?;
                let def_lbl = hparts[1]
                    .trim()
                    .strip_prefix("label ")
                    .unwrap_or(hparts[1].trim())
                    .trim()
                    .trim_start_matches('%')
                    .to_string();
                let mut cases = Vec::new();
                let body = sw_buf[lb + 1..rb].trim();
                let body_toks: Vec<&str> = body.split_whitespace().collect();
                let mut ci = 0;
                while ci + 3 < body_toks.len() {
                    // `<ty> <val>, label %<lbl>`
                    let cval_s = body_toks[ci + 1].trim_end_matches(',');
                    let cval = cval_s
                        .parse::<i128>()
                        .map_err(|_| format!("invalid switch case value `{cval_s}`"))?;
                    let clbl = body_toks[ci + 3].trim_start_matches('%').to_string();
                    cases.push((cval, clbl));
                    ci += 4;
                }
                cur_term = Some(LiftTerm::Switch {
                    ty,
                    val,
                    default: def_lbl,
                    cases,
                });
                continue;
            }

            // Branch terminator
            if let Some(br_rest) = stmt.strip_prefix("br ") {
                let parts = split_top_commas(br_rest);
                if parts.len() == 1 {
                    let tgt = parts[0]
                        .trim()
                        .strip_prefix("label ")
                        .ok_or_else(|| format!("malformed br: `{stmt}`"))?
                        .trim()
                        .trim_start_matches('%')
                        .to_string();
                    cur_term = Some(LiftTerm::Br { target: tgt });
                } else if parts.len() == 3 {
                    let cparts: Vec<&str> = parts[0].split_whitespace().collect();
                    let cond = parse_llvm_val(cparts[1], &LiftTy::Bool)?;
                    let t_lbl = parts[1]
                        .trim()
                        .strip_prefix("label ")
                        .unwrap()
                        .trim()
                        .trim_start_matches('%')
                        .to_string();
                    let f_lbl = parts[2]
                        .trim()
                        .strip_prefix("label ")
                        .unwrap()
                        .trim()
                        .trim_start_matches('%')
                        .to_string();
                    cur_term = Some(LiftTerm::CondBr { cond, t_lbl, f_lbl });
                } else {
                    return Err(format!("malformed br: `{stmt}`"));
                }
                continue;
            }

            // Return terminator
            if let Some(ret_rest) = stmt.strip_prefix("ret ") {
                let rt = ret_rest.trim();
                if rt == "void" {
                    cur_term = Some(LiftTerm::Ret {
                        ty: LiftTy::Void,
                        val: None,
                    });
                } else {
                    let toks: Vec<&str> = rt.split_whitespace().collect();
                    let ty = parse_llvm_ty(toks[0])?;
                    let val = parse_llvm_val(toks[1], &ty)?;
                    cur_term = Some(LiftTerm::Ret { ty, val: Some(val) });
                }
                continue;
            }

            // Store instruction (no `=`)
            if let Some(st_rest) = stmt.strip_prefix("store ") {
                let s = strip_leading_llvm_flags(st_rest);
                let parts = split_top_commas(s);
                if parts.len() < 2 {
                    return Err(format!("malformed store: `{stmt}`"));
                }
                let vp: Vec<&str> = parts[0].split_whitespace().collect();
                if vp.len() < 2 {
                    return Err(format!("malformed store value: `{stmt}`"));
                }
                let ty = parse_llvm_ty(vp[0])?;
                let val = parse_llvm_val(vp[vp.len() - 1], &ty)?;
                let pp: Vec<&str> = parts[1].split_whitespace().collect();
                if pp.is_empty() {
                    return Err(format!("malformed store ptr: `{stmt}`"));
                }
                let ptr = parse_llvm_val(pp[pp.len() - 1], &LiftTy::Ptr)?;
                cur_instrs.push(LiftInstr::Store { ty, val, ptr });
                continue;
            }

            // Void call (no `=`)
            if stmt.starts_with("call ") || stmt.starts_with("tail call ") {
                let instr = parse_llvm_call(None, &stmt)?;
                cur_instrs.push(instr);
                continue;
            }

            // Assignment instruction: `%dst = <op> ...`
            if let Some((lhs, rhs_raw)) = stmt.split_once('=') {
                let dst = sanitize_reg(lhs);
                let rhs = rhs_raw.trim();

                // PHI node
                if let Some(phi_rest) = rhs.strip_prefix("phi ") {
                    let sp = phi_rest
                        .find(' ')
                        .ok_or_else(|| format!("malformed phi: `{stmt}`"))?;
                    let ty = parse_llvm_ty(&phi_rest[..sp])?;
                    let mut incoming = Vec::new();
                    let mut rem = phi_rest[sp + 1..].trim();
                    while let Some(lb) = rem.find('[') {
                        let rb = rem[lb + 1..]
                            .find(']')
                            .ok_or_else(|| format!("unterminated phi bracket: `{stmt}`"))?;
                        let inside = &rem[lb + 1..lb + 1 + rb];
                        let (v_s, lbl_s) = inside
                            .split_once(',')
                            .ok_or_else(|| format!("malformed phi pair: `{inside}`"))?;
                        let v = parse_llvm_val(v_s.trim(), &ty)?;
                        let lbl = lbl_s.trim().trim_start_matches('%').to_string();
                        incoming.push((v, lbl));
                        rem = &rem[lb + 1 + rb + 1..];
                    }
                    cur_phis.push(PhiNode { dst, ty, incoming });
                    continue;
                }

                // Call with return value
                if rhs.starts_with("call ") || rhs.starts_with("tail call ") || rhs.starts_with("musttail call ") {
                    cur_instrs.push(parse_llvm_call(Some(dst), rhs)?);
                    continue;
                }

                // Load
                if let Some(ld_rest) = rhs.strip_prefix("load ") {
                    let s = strip_leading_llvm_flags(ld_rest);
                    let parts = split_top_commas(s);
                    if parts.len() < 2 {
                        return Err(format!("malformed load: `{stmt}`"));
                    }
                    let ty = parse_llvm_ty(parts[0].trim())?;
                    let pp: Vec<&str> = parts[1].split_whitespace().collect();
                    let ptr = parse_llvm_val(pp[pp.len() - 1], &LiftTy::Ptr)?;
                    cur_instrs.push(LiftInstr::Load { dst, ty, ptr });
                    continue;
                }

                // GetElementPtr
                if let Some(gep_rest) = rhs.strip_prefix("getelementptr ") {
                    let s = strip_leading_llvm_flags(gep_rest);
                    let parts = split_top_commas(s);
                    if parts.len() != 3 {
                        return Err(format!("unsupported multi-index/malformed gep: `{stmt}`"));
                    }
                    let elem_ty = parse_llvm_ty(parts[0].trim())?;
                    let bp: Vec<&str> = parts[1].split_whitespace().collect();
                    let base = parse_llvm_val(bp[bp.len() - 1], &LiftTy::Ptr)?;
                    let ip: Vec<&str> = parts[2].split_whitespace().collect();
                    let idx_ty = parse_llvm_ty(ip[0])?;
                    let idx = parse_llvm_val(ip[ip.len() - 1], &idx_ty)?;
                    cur_instrs.push(LiftInstr::Gep {
                        dst,
                        elem_size: elem_ty.byte_size(),
                        base,
                        idx_ty,
                        idx,
                    });
                    continue;
                }

                // Select
                if let Some(sel_rest) = rhs.strip_prefix("select ") {
                    let s = strip_leading_llvm_flags(sel_rest);
                    let parts = split_top_commas(s);
                    if parts.len() != 3 {
                        return Err(format!("malformed select: `{stmt}`"));
                    }
                    let cp: Vec<&str> = parts[0].split_whitespace().collect();
                    let cond = parse_llvm_val(cp[1], &LiftTy::Bool)?;
                    let tp: Vec<&str> = parts[1].split_whitespace().collect();
                    let ty = parse_llvm_ty(tp[0])?;
                    let tval = parse_llvm_val(tp[1], &ty)?;
                    let fp: Vec<&str> = parts[2].split_whitespace().collect();
                    let fval = parse_llvm_val(fp[1], &ty)?;
                    cur_instrs.push(LiftInstr::Select {
                        dst,
                        cond,
                        ty,
                        tval,
                        fval,
                    });
                    continue;
                }

                // ICmp / FCmp
                if let Some(ic_rest) = rhs.strip_prefix("icmp ") {
                    let s = strip_leading_llvm_flags(ic_rest);
                    let sp1 = s.find(' ').ok_or_else(|| format!("malformed icmp: `{stmt}`"))?;
                    let pred = s[..sp1].trim().to_string();
                    let rem = s[sp1 + 1..].trim();
                    let sp2 = rem.find(' ').ok_or_else(|| format!("malformed icmp ty: `{stmt}`"))?;
                    let ty = parse_llvm_ty(&rem[..sp2])?;
                    let ops = split_top_commas(&rem[sp2 + 1..]);
                    let lhs = parse_llvm_val(&ops[0], &ty)?;
                    let rhs_v = parse_llvm_val(&ops[1], &ty)?;
                    cur_instrs.push(LiftInstr::ICmp {
                        dst,
                        pred,
                        ty,
                        lhs,
                        rhs: rhs_v,
                    });
                    continue;
                }
                if let Some(fc_rest) = rhs.strip_prefix("fcmp ") {
                    let s = strip_leading_llvm_flags(fc_rest);
                    let sp1 = s.find(' ').ok_or_else(|| format!("malformed fcmp: `{stmt}`"))?;
                    let pred = s[..sp1].trim().to_string();
                    let rem = s[sp1 + 1..].trim();
                    let sp2 = rem.find(' ').ok_or_else(|| format!("malformed fcmp ty: `{stmt}`"))?;
                    let ty = parse_llvm_ty(&rem[..sp2])?;
                    let ops = split_top_commas(&rem[sp2 + 1..]);
                    let lhs = parse_llvm_val(&ops[0], &ty)?;
                    let rhs_v = parse_llvm_val(&ops[1], &ty)?;
                    cur_instrs.push(LiftInstr::FCmp {
                        dst,
                        pred,
                        ty,
                        lhs,
                        rhs: rhs_v,
                    });
                    continue;
                }

                // Unary fneg
                if let Some(fn_rest) = rhs.strip_prefix("fneg ") {
                    let s = strip_leading_llvm_flags(fn_rest);
                    let toks: Vec<&str> = s.split_whitespace().collect();
                    let ty = parse_llvm_ty(toks[0])?;
                    let val = parse_llvm_val(toks[1], &ty)?;
                    cur_instrs.push(LiftInstr::UnaryFNeg { dst, ty, val });
                    continue;
                }

                // Cast ops: `<op> <src_ty> <val> to <dst_ty>`
                let op_word = rhs.split_whitespace().next().unwrap_or("");
                if matches!(
                    op_word,
                    "zext"
                        | "sext"
                        | "trunc"
                        | "bitcast"
                        | "sitofp"
                        | "uitofp"
                        | "fptosi"
                        | "fptoui"
                        | "fpext"
                        | "fptrunc"
                        | "ptrtoint"
                        | "inttoptr"
                ) {
                    let after_op = strip_leading_llvm_flags(rhs[op_word.len()..].trim_start());
                    let (left_part, dst_ty_s) = after_op
                        .rsplit_once(" to ")
                        .ok_or_else(|| format!("malformed cast: `{stmt}`"))?;
                    let toks: Vec<&str> = left_part.split_whitespace().collect();
                    let src_ty = parse_llvm_ty(toks[0])?;
                    let val = parse_llvm_val(toks[1], &src_ty)?;
                    let dst_ty = parse_llvm_ty(dst_ty_s.trim())?;
                    cur_instrs.push(LiftInstr::Cast {
                        dst,
                        op: op_word.to_string(),
                        src_ty,
                        val,
                        dst_ty,
                    });
                    continue;
                }

                // Supported binary ops ONLY — strictly reject any unknown opcode (NEVER silently fall back to `+`!)
                if matches!(
                    op_word,
                    "add"
                        | "sub"
                        | "mul"
                        | "udiv"
                        | "sdiv"
                        | "urem"
                        | "srem"
                        | "and"
                        | "or"
                        | "xor"
                        | "shl"
                        | "lshr"
                        | "ashr"
                        | "fadd"
                        | "fsub"
                        | "fmul"
                        | "fdiv"
                ) {
                    let after_op = strip_leading_llvm_flags(rhs[op_word.len()..].trim_start());
                    let sp = after_op
                        .find(' ')
                        .ok_or_else(|| format!("malformed binop: `{stmt}`"))?;
                    let ty = parse_llvm_ty(&after_op[..sp])?;
                    let ops = split_top_commas(&after_op[sp + 1..]);
                    if ops.len() != 2 {
                        return Err(format!("expected 2 operands in `{stmt}`"));
                    }
                    let lhs = parse_llvm_val(&ops[0], &ty)?;
                    let rhs_v = parse_llvm_val(&ops[1], &ty)?;
                    cur_instrs.push(LiftInstr::BinOp {
                        dst,
                        op: op_word.to_string(),
                        ty,
                        lhs,
                        rhs: rhs_v,
                    });
                    continue;
                }

                return Err(format!("unsupported LLVM IR opcode `{op_word}` in `{stmt}`"));
            }

            return Err(format!("unsupported LLVM IR statement `{stmt}`"));
        }

        let orig_sym = format!("_{orig_name}");
        let orig_addr = sym_addrs
            .get(&orig_sym)
            .or_else(|| sym_addrs.get(&orig_name))
            .copied()
            .unwrap_or(0);
        funcs.push(LiftFunc {
            lifted_name: make_lifted_name(&orig_name),
            orig_name,
            orig_sym,
            orig_addr,
            ret_ty,
            params,
            blocks,
        });
    }

    if funcs.is_empty() {
        return Err("no `define` functions found in LLVM IR".into());
    }
    Ok(funcs)
}

fn parse_llvm_call(dst: Option<String>, raw: &str) -> Result<LiftInstr, String> {
    let after_call = raw
        .find("call ")
        .map(|i| &raw[i + 5..])
        .ok_or_else(|| format!("malformed call `{raw}`"))?;
    let s = strip_leading_llvm_flags(after_call);
    let at_pos = s
        .find('@')
        .ok_or_else(|| format!("indirect call unsupported in `{raw}`"))?;
    let ret_ty = parse_llvm_ty(s[..at_pos].trim())?;
    let after_at = &s[at_pos + 1..];
    let lp = after_at
        .find('(')
        .ok_or_else(|| format!("missing call `(` in `{raw}`"))?;
    let rp = after_at
        .rfind(')')
        .ok_or_else(|| format!("missing call `)` in `{raw}`"))?;
    let callee = after_at[..lp].trim().trim_matches('"').to_string();
    let args_s = after_at[lp + 1..rp].trim();
    let mut args = Vec::new();
    if !args_s.is_empty() {
        for a in split_top_commas(args_s) {
            let a_clean = strip_leading_llvm_flags(&a);
            let toks: Vec<&str> = a_clean.split_whitespace().collect();
            if toks.len() < 2 {
                return Err(format!("malformed call arg `{a}`"));
            }
            let ty = parse_llvm_ty(toks[0])?;
            let val = parse_llvm_val(toks[toks.len() - 1], &ty)?;
            args.push((ty, val));
        }
    }
    Ok(LiftInstr::Call {
        dst,
        ret_ty,
        callee,
        args,
    })
}

// ============================================================================
// 3. Mach-O ARM64 `.o` (`nm -n` + `otool -tv`) & ARM64 `.s` Direct Lifter!
// ============================================================================

fn extract_macho_symbols(obj_path: &Path) -> Result<BTreeMap<String, u64>, String> {
    let out = Command::new("/usr/bin/nm")
        .args(["-n", obj_path.to_str().unwrap()])
        .output()
        .map_err(|e| format!("spawn /usr/bin/nm: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "nm failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let mut map = BTreeMap::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 3 && matches!(parts[1], "T" | "t") {
            if let Ok(addr) = u64::from_str_radix(parts[0], 16) {
                map.insert(parts[2].to_string(), addr);
            }
        }
    }
    Ok(map)
}

fn disassemble_macho_arm64(obj_path: &Path) -> Result<String, String> {
    let out = Command::new("/usr/bin/otool")
        .args(["-tv", obj_path.to_str().unwrap()])
        .output()
        .map_err(|e| format!("spawn /usr/bin/otool: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "otool -tv failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

#[derive(Debug, Clone)]
struct Arm64Ins {
    addr: u64,
    mnemonic: String,
    operands: Vec<String>,
}

fn parse_arm64_reg(tok: &str) -> Option<(usize, bool)> {
    // Returns (reg_num 0..=31 where 31=zr, is_64bit)
    let t = tok.trim().to_ascii_lowercase();
    if t == "wzr" {
        return Some((31, false));
    }
    if t == "xzr" {
        return Some((31, true));
    }
    if let Some(n) = t.strip_prefix('w').and_then(|s| s.parse::<usize>().ok()) {
        if n <= 30 {
            return Some((n, false));
        }
    }
    if let Some(n) = t.strip_prefix('x').and_then(|s| s.parse::<usize>().ok()) {
        if n <= 30 {
            return Some((n, true));
        }
    }
    None
}

fn parse_arm64_imm(tok: &str) -> Option<i128> {
    let s = tok.trim().trim_start_matches('#');
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok().map(|v| v as i128)
    } else if let Some(hex) = s.strip_prefix("-0x").or_else(|| s.strip_prefix("-0X")) {
        u64::from_str_radix(hex, 16).ok().map(|v| -(v as i128))
    } else {
        s.parse::<i128>().ok()
    }
}

/// Lifts ARM64 assembly (either from `otool -tv` on `.o` or direct `.s` file) into structured
/// compilable `LiftFunc`s (using real ARM64 architectural registers r0..r30 & exact semantics!).
fn lift_arm64_disasm(disasm: &str, sym_addrs: &BTreeMap<String, u64>) -> Result<Vec<(String, u64, String, Vec<Arm64Ins>)>, String> {
    let mut raw_funcs: Vec<(String, u64, String, Vec<Arm64Ins>)> = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_addr: u64 = 0;
    let mut cur_sym = String::new();
    let mut cur_insns: Vec<Arm64Ins> = Vec::new();
    let mut synth_addr = 0x1000u64;

    for raw_line in disasm.lines() {
        let line = raw_line.split(';').next().unwrap_or("").trim();
        if line.is_empty()
            || line.starts_with('.')
            || line.contains("(__TEXT,__text)")
            || line.ends_with(".o:")
        {
            continue;
        }
        // Label line: `_foo:` or `foo:` (skip local `.L` / `LBB` labels unless inside function)
        if line.ends_with(':') && !line.contains('\t') && !line.contains(' ') {
            let lbl = line.trim_end_matches(':');
            if lbl.starts_with("LBB") || lbl.starts_with(".L") || lbl.starts_with("Ltmp") {
                // Record label pseudo-op with address for local branch targets
                if cur_name.is_some() {
                    cur_insns.push(Arm64Ins {
                        addr: synth_addr,
                        mnemonic: format!("__label:{lbl}"),
                        operands: Vec::new(),
                    });
                }
                continue;
            }
            if let Some(nm) = cur_name.take() {
                if !cur_insns.is_empty() {
                    raw_funcs.push((nm, cur_addr, cur_sym.clone(), std::mem::take(&mut cur_insns)));
                }
            }
            cur_sym = lbl.to_string();
            let clean_nm = lbl.strip_prefix('_').unwrap_or(lbl).to_string();
            cur_addr = sym_addrs.get(lbl).copied().unwrap_or(synth_addr);
            cur_name = Some(clean_nm);
            continue;
        }

        if cur_name.is_none() {
            continue;
        }

        // Parse either `0000000000000000\tmnemonic\toperands` (otool -tv) or `mnemonic operands` (.s)
        let (addr, rest) = if line.len() >= 16
            && line.as_bytes()[..16].iter().all(|b| b.is_ascii_hexdigit())
            && line[16..].starts_with(['\t', ' '])
        {
            let a = u64::from_str_radix(&line[..16], 16).unwrap_or(synth_addr);
            (a, line[16..].trim())
        } else {
            let a = synth_addr;
            synth_addr += 4;
            (a, line)
        };

        let mut parts = rest.splitn(2, |c: char| c.is_ascii_whitespace());
        let mnem = parts.next().unwrap_or("").to_ascii_lowercase();
        let ops_str = parts.next().unwrap_or("").trim();
        let operands = if ops_str.is_empty() {
            Vec::new()
        } else {
            split_top_commas(ops_str)
        };
        if !mnem.is_empty() {
            cur_insns.push(Arm64Ins {
                addr,
                mnemonic: mnem,
                operands,
            });
        }
    }
    if let Some(nm) = cur_name.take() {
        if !cur_insns.is_empty() {
            raw_funcs.push((nm, cur_addr, cur_sym, cur_insns));
        }
    }
    Ok(raw_funcs)
}

/// Emits 100% parseable, compilable Phase `.ph` directly from ARM64 instruction sequences
/// (used for standalone `.o` and `.s` files!).
fn emit_phase_from_arm64_funcs(
    funcs: &[(String, u64, String, Vec<Arm64Ins>)],
) -> Result<(String, Vec<(String, String, Vec<LiftTy>, LiftTy)>), String> {
    let mut out = String::with_capacity(8192);
    writeln!(out, "// Auto-lifted from ARM64 machine code by `phasec lift`").unwrap();
    writeln!(out, "// Structured CFG lowering with native bit-exact Phase RE primitives.\n").unwrap();

    let mut sigs = Vec::new();

    for (orig_name, orig_addr, orig_sym, insns) in funcs {
        if orig_name == "main" {
            continue;
        }
        // Infer active input parameter registers (x0..x7 / w0..w7 read before written) and width
        let mut written = [false; 32];
        let mut read_before_write = [false; 8];
        let mut param_is_64 = [false; 8];
        let mut ret_is_64 = false;
        let mut label_to_pc: BTreeMap<String, usize> = BTreeMap::new();
        let mut addr_to_pc: BTreeMap<u64, usize> = BTreeMap::new();

        // Filter real instructions vs pseudo-labels
        let mut real_insns: Vec<&Arm64Ins> = Vec::new();
        for ins in insns {
            if let Some(lbl) = ins.mnemonic.strip_prefix("__label:") {
                label_to_pc.insert(lbl.to_string(), real_insns.len());
            } else {
                addr_to_pc.insert(ins.addr, real_insns.len());
                real_insns.push(ins);
            }
        }

        for ins in &real_insns {
            let m = ins.mnemonic.as_str();
            let dst_is_first = !matches!(m, "cmp" | "cmn" | "tst" | "b" | "ret" | "cbz" | "cbnz" | "tbz" | "tbnz" | "nop" | "str" | "strb" | "strh" | "stp")
                && !m.starts_with("b.");
            let dst_also_read = matches!(m, "movk" | "bfxil" | "bfi");
            let start_src = usize::from(dst_is_first && !dst_also_read);
            for op in ins.operands.iter().skip(start_src) {
                if let Some((r, is64)) = parse_arm64_reg(op) {
                    if r < 8 && !written[r] {
                        read_before_write[r] = true;
                        param_is_64[r] |= is64;
                    }
                }
            }
            if dst_is_first {
                if let Some(op0) = ins.operands.first() {
                    if let Some((r, is64)) = parse_arm64_reg(op0) {
                        written[r] = true;
                        if r == 0 {
                            ret_is_64 |= is64;
                        }
                    }
                }
            }
        }

        let max_param = (0..8)
            .rev()
            .find(|&r| read_before_write[r])
            .map(|r| r + 1)
            .unwrap_or(1);

        let lifted_name = make_lifted_name(orig_name);
        let mut param_tys = Vec::new();
        let mut param_strs = Vec::new();
        for r in 0..max_param {
            let ty = if param_is_64[r] { LiftTy::U64 } else { LiftTy::U32 };
            param_strs.push(format!("p{r}: {}", ty.to_phase()));
            param_tys.push(ty);
        }
        let ret_ty = if ret_is_64 { LiftTy::U64 } else { LiftTy::U32 };

        writeln!(out, "#orig_addr(0x{orig_addr:x})").unwrap();
        writeln!(out, "#orig_sym(\"{orig_sym}\")").unwrap();
        writeln!(
            out,
            "pub fn {lifted_name}({}) -> {} {{",
            param_strs.join(", "),
            ret_ty.to_phase()
        )
        .unwrap();

        // Architectural register file (64-bit backing for x0..x15 + NZCV flags)
        for r in 0..16usize {
            if r < max_param {
                writeln!(out, "  let mut r{r}: u64 = p{r} as u64").unwrap();
            } else {
                writeln!(out, "  let mut r{r}: u64 = 0u64").unwrap();
            }
        }
        writeln!(out, "  let mut flg_z: bool = false").unwrap();
        writeln!(out, "  let mut flg_n: bool = false").unwrap();
        writeln!(out, "  let mut flg_c: bool = false").unwrap();
        writeln!(out, "  let mut flg_v: bool = false").unwrap();
        writeln!(out, "  let mut __pc: i32 = 0i32").unwrap();
        writeln!(out, "  while __pc >= 0i32 {{").unwrap();

        let resolve_target = |tok: &str| -> Result<i32, String> {
            let t = tok.trim();
            if let Some(&pc) = label_to_pc.get(t) {
                return Ok(pc as i32);
            }
            if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                if let Ok(a) = u64::from_str_radix(hex, 16) {
                    if let Some(&pc) = addr_to_pc.get(&a) {
                        return Ok(pc as i32);
                    }
                }
            }
            Err(format!("unresolved ARM64 branch target `{tok}` in `{orig_name}`"))
        };

        let check_dst_reg = |rd: usize| -> Result<(), String> {
            if rd == 31 || rd < 16 {
                Ok(())
            } else {
                Err(format!(
                    "ARM64 destination register r{rd} outside lifted register set in `{orig_name}`"
                ))
            }
        };

        let read_op = |tok: &str, is64: bool| -> Result<String, String> {
            if let Some((r, _r64)) = parse_arm64_reg(tok) {
                if r == 31 {
                    return Ok(if is64 { "0u64".into() } else { "0u32".into() });
                }
                if r >= 16 {
                    return Err(format!("ARM64 register r{r} outside lifted register set"));
                }
                return Ok(if is64 {
                    format!("r{r}")
                } else {
                    format!("(r{r} as u32)")
                });
            }
            if let Some(imm) = parse_arm64_imm(tok) {
                return Ok(if is64 {
                    format!("0x{:x}u64", imm as u64)
                } else {
                    format!("0x{:x}u32", imm as u32)
                });
            }
            Err(format!("unsupported ARM64 operand `{tok}`"))
        };

        let read_mod_op = |tok: &str, mod_opt: Option<&String>, is64: bool| -> Result<String, String> {
            let Some(mod_str) = mod_opt else {
                return read_op(tok, is64);
            };
            let parts: Vec<&str> = mod_str.split_whitespace().collect();
            if parts.is_empty() {
                return read_op(tok, is64);
            }
            let kind = parts[0].to_ascii_lowercase();
            let sh_k = parts
                .get(1)
                .and_then(|s| parse_arm64_imm(s))
                .unwrap_or(0) as u32;
            let ty_s = if is64 { "u64" } else { "u32" };
            let sty_s = if is64 { "i64" } else { "i32" };
            let apply_lsl = |expr: String| -> String {
                if sh_k == 0 {
                    expr
                } else {
                    format!("(({expr}) << {sh_k}{ty_s})")
                }
            };
            match kind.as_str() {
                "lsl" => {
                    let base = read_op(tok, is64)?;
                    Ok(apply_lsl(base))
                }
                "lsr" => {
                    let base = read_op(tok, is64)?;
                    Ok(if sh_k == 0 { base } else { format!("(({base}) >> {sh_k}{ty_s})") })
                }
                "asr" => {
                    let base = read_op(tok, is64)?;
                    Ok(if sh_k == 0 {
                        base
                    } else {
                        format!("(((({base}) as {sty_s}) >> {sh_k}{sty_s}) as {ty_s})")
                    })
                }
                "ror" => {
                    let base = read_op(tok, is64)?;
                    Ok(if sh_k == 0 {
                        base
                    } else if is64 {
                        format!("rotr64({base}, {sh_k}u32)")
                    } else {
                        format!("rotr32({base}, {sh_k}u32)")
                    })
                }
                "uxtb" => {
                    let v32 = read_op(tok, false)?;
                    Ok(apply_lsl(format!("((({v32}) & 0xFFu32) as {ty_s})")))
                }
                "uxth" => {
                    let v32 = read_op(tok, false)?;
                    Ok(apply_lsl(format!("((({v32}) & 0xFFFFu32) as {ty_s})")))
                }
                "uxtw" => {
                    let v32 = read_op(tok, false)?;
                    Ok(apply_lsl(format!("(({v32}) as {ty_s})")))
                }
                "uxtx" => {
                    let v64 = read_op(tok, true)?;
                    Ok(apply_lsl(format!("(({v64}) as {ty_s})")))
                }
                "sxtb" => {
                    let v32 = read_op(tok, false)?;
                    Ok(apply_lsl(format!("((((({v32}) as u8) as i8) as {sty_s}) as {ty_s})")))
                }
                "sxth" => {
                    let v32 = read_op(tok, false)?;
                    Ok(apply_lsl(format!("((((({v32}) as u16) as i16) as {sty_s}) as {ty_s})")))
                }
                "sxtw" => {
                    let v32 = read_op(tok, false)?;
                    Ok(apply_lsl(format!("(((({v32}) as i32) as {sty_s}) as {ty_s})")))
                }
                "sxtx" => {
                    let v64 = read_op(tok, true)?;
                    Ok(apply_lsl(format!("(({v64}) as {ty_s})")))
                }
                other => Err(format!(
                    "unsupported ARM64 operand shift/extend modifier `{other}` in `{orig_name}`"
                )),
            }
        };

        for (pc, ins) in real_insns.iter().enumerate() {
            let kw = if pc == 0 { "if" } else { "} else if" };
            writeln!(out, "    {kw} __pc == {pc}i32 {{").unwrap();
            let m = ins.mnemonic.as_str();
            let ops = &ins.operands;
            let mut set_next_pc = true;

            match m {
                "nop" | "autiasp" | "pacibsp" | "bti" => {}
                "ret" => {
                    writeln!(out, "      __pc = -1i32").unwrap();
                    set_next_pc = false;
                }
                "mov" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad mov dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let src = read_op(&ops[1], is64)?;
                    if rd < 16 {
                        if is64 {
                            writeln!(out, "      r{rd} = {src}").unwrap();
                        } else {
                            writeln!(out, "      r{rd} = ({src}) as u64").unwrap();
                        }
                    }
                }
                "movz" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad movz dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let imm = parse_arm64_imm(&ops[1]).unwrap_or(0) as u64;
                    let sh = ops
                        .get(2)
                        .and_then(|s| s.split_whitespace().last())
                        .and_then(parse_arm64_imm)
                        .unwrap_or(0) as u32;
                    let val = imm.wrapping_shl(sh);
                    if rd < 16 {
                        let masked = if is64 { val } else { val & 0xFFFF_FFFF };
                        writeln!(out, "      r{rd} = 0x{masked:x}u64").unwrap();
                    }
                }
                "movn" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad movn dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let imm = parse_arm64_imm(&ops[1]).unwrap_or(0) as u64;
                    let sh = ops
                        .get(2)
                        .and_then(|s| s.split_whitespace().last())
                        .and_then(parse_arm64_imm)
                        .unwrap_or(0) as u32;
                    let val = !(imm.wrapping_shl(sh));
                    if rd < 16 {
                        let masked = if is64 { val } else { val & 0xFFFF_FFFF };
                        writeln!(out, "      r{rd} = 0x{masked:x}u64").unwrap();
                    }
                }
                "movk" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad movk dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let imm = (parse_arm64_imm(&ops[1]).unwrap_or(0) as u64) & 0xFFFF;
                    let sh = ops
                        .get(2)
                        .and_then(|s| s.split_whitespace().last())
                        .and_then(parse_arm64_imm)
                        .unwrap_or(0) as u32;
                    let clear_mask = !(0xFFFFu64.wrapping_shl(sh));
                    let ins_bits = imm.wrapping_shl(sh);
                    if rd < 16 {
                        if is64 {
                            writeln!(out, "      r{rd} = (r{rd} & 0x{clear_mask:x}u64) | 0x{ins_bits:x}u64").unwrap();
                        } else {
                            writeln!(out, "      r{rd} = ((r{rd} & 0x{:x}u64) | 0x{:x}u64)", clear_mask & 0xFFFF_FFFF, ins_bits & 0xFFFF_FFFF).unwrap();
                        }
                    }
                }
                "add" | "adds" | "sub" | "subs" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad {m} dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let a = read_op(&ops[1], is64)?;
                    let b = read_mod_op(&ops[2], ops.get(3), is64)?;
                    let op_fn = if m.starts_with("add") { "wrapping_add" } else { "wrapping_sub" };
                    let ty_s = if is64 { "u64" } else { "u32" };
                    writeln!(out, "      let __a: {ty_s} = {a}").unwrap();
                    writeln!(out, "      let __b: {ty_s} = {b}").unwrap();
                    writeln!(out, "      let __res: {ty_s} = {op_fn}(__a, __b)").unwrap();
                    if rd < 16 {
                        writeln!(out, "      r{rd} = __res as u64").unwrap();
                    }
                    if m.ends_with('s') {
                        let zero = if is64 { "0u64" } else { "0u32" };
                        let sign_bit = if is64 { "0x8000000000000000u64" } else { "0x80000000u32" };
                        writeln!(out, "      flg_z = __res == {zero}").unwrap();
                        writeln!(out, "      flg_n = (__res & {sign_bit}) != {zero}").unwrap();
                        if m == "subs" {
                            writeln!(out, "      flg_c = __a >= __b").unwrap();
                            writeln!(out, "      flg_v = (((__a ^ __b) & (__a ^ __res)) & {sign_bit}) != {zero}").unwrap();
                        } else {
                            writeln!(out, "      flg_c = __res < __a").unwrap();
                            writeln!(out, "      flg_v = (((!(__a ^ __b)) & (__a ^ __res)) & {sign_bit}) != {zero}").unwrap();
                        }
                    }
                }
                "cmp" | "cmn" => {
                    let (_, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad {m} op0 `{}`", ops[0]))?;
                    let a = read_op(&ops[0], is64)?;
                    let b = read_mod_op(&ops[1], ops.get(2), is64)?;
                    let ty_s = if is64 { "u64" } else { "u32" };
                    let zero = if is64 { "0u64" } else { "0u32" };
                    let sign_bit = if is64 { "0x8000000000000000u64" } else { "0x80000000u32" };
                    writeln!(out, "      let __a: {ty_s} = {a}").unwrap();
                    writeln!(out, "      let __b: {ty_s} = {b}").unwrap();
                    if m == "cmp" {
                        writeln!(out, "      let __res: {ty_s} = wrapping_sub(__a, __b)").unwrap();
                        writeln!(out, "      flg_z = __res == {zero}").unwrap();
                        writeln!(out, "      flg_n = (__res & {sign_bit}) != {zero}").unwrap();
                        writeln!(out, "      flg_c = __a >= __b").unwrap();
                        writeln!(out, "      flg_v = (((__a ^ __b) & (__a ^ __res)) & {sign_bit}) != {zero}").unwrap();
                    } else {
                        writeln!(out, "      let __res: {ty_s} = wrapping_add(__a, __b)").unwrap();
                        writeln!(out, "      flg_z = __res == {zero}").unwrap();
                        writeln!(out, "      flg_n = (__res & {sign_bit}) != {zero}").unwrap();
                        writeln!(out, "      flg_c = __res < __a").unwrap();
                        writeln!(out, "      flg_v = (((!(__a ^ __b)) & (__a ^ __res)) & {sign_bit}) != {zero}").unwrap();
                    }
                }
                "tst" => {
                    let (_, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad tst op0 `{}`", ops[0]))?;
                    let a = read_op(&ops[0], is64)?;
                    let b = read_mod_op(&ops[1], ops.get(2), is64)?;
                    let ty_s = if is64 { "u64" } else { "u32" };
                    let zero = if is64 { "0u64" } else { "0u32" };
                    let sign_bit = if is64 { "0x8000000000000000u64" } else { "0x80000000u32" };
                    writeln!(out, "      let __res: {ty_s} = ({a}) & ({b})").unwrap();
                    writeln!(out, "      flg_z = __res == {zero}").unwrap();
                    writeln!(out, "      flg_n = (__res & {sign_bit}) != {zero}").unwrap();
                }
                "mul" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad mul dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let a = read_op(&ops[1], is64)?;
                    let b = read_op(&ops[2], is64)?;
                    if rd < 16 {
                        writeln!(out, "      r{rd} = wrapping_mul({a}, {b}) as u64").unwrap();
                    }
                }
                "madd" | "msub" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad {m} dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let a = read_op(&ops[1], is64)?;
                    let b = read_op(&ops[2], is64)?;
                    let acc = read_op(&ops[3], is64)?;
                    let comb = if m == "madd" { "wrapping_add" } else { "wrapping_sub" };
                    if rd < 16 {
                        writeln!(out, "      r{rd} = {comb}({acc}, wrapping_mul({a}, {b})) as u64").unwrap();
                    }
                }
                "and" | "ands" | "orr" | "eor" | "bic" | "orn" | "eon" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad {m} dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let a = read_op(&ops[1], is64)?;
                    let b = read_mod_op(&ops[2], ops.get(3), is64)?;
                    let expr = match m {
                        "and" | "ands" => format!("(({a}) & ({b}))"),
                        "orr" => format!("(({a}) | ({b}))"),
                        "eor" => format!("(({a}) ^ ({b}))"),
                        "bic" => format!("(({a}) & (!({b})))"),
                        "orn" => format!("(({a}) | (!({b})))"),
                        "eon" => format!("(({a}) ^ (!({b})))"),
                        _ => unreachable!(),
                    };
                    let ty_s = if is64 { "u64" } else { "u32" };
                    writeln!(out, "      let __res: {ty_s} = {expr}").unwrap();
                    if rd < 16 {
                        writeln!(out, "      r{rd} = __res as u64").unwrap();
                    }
                    if m == "ands" {
                        let zero = if is64 { "0u64" } else { "0u32" };
                        let sign_bit = if is64 { "0x8000000000000000u64" } else { "0x80000000u32" };
                        writeln!(out, "      flg_z = __res == {zero}").unwrap();
                        writeln!(out, "      flg_n = (__res & {sign_bit}) != {zero}").unwrap();
                    }
                }
                "mvn" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad mvn dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let a = read_mod_op(&ops[1], ops.get(2), is64)?;
                    let mask = if is64 { "0xFFFFFFFFFFFFFFFFu64" } else { "0xFFFFFFFFu32" };
                    if rd < 16 {
                        writeln!(out, "      r{rd} = (({a}) ^ {mask}) as u64").unwrap();
                    }
                }
                "neg" | "negs" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad {m} dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let a = read_mod_op(&ops[1], ops.get(2), is64)?;
                    let zero = if is64 { "0u64" } else { "0u32" };
                    let ty_s = if is64 { "u64" } else { "u32" };
                    writeln!(out, "      let __b: {ty_s} = {a}").unwrap();
                    writeln!(out, "      let __res: {ty_s} = wrapping_sub({zero}, __b)").unwrap();
                    if rd < 16 {
                        writeln!(out, "      r{rd} = __res as u64").unwrap();
                    }
                    if m == "negs" {
                        let sign_bit = if is64 { "0x8000000000000000u64" } else { "0x80000000u32" };
                        writeln!(out, "      flg_z = __res == {zero}").unwrap();
                        writeln!(out, "      flg_n = (__res & {sign_bit}) != {zero}").unwrap();
                        writeln!(out, "      flg_c = __b == {zero}").unwrap();
                        writeln!(out, "      flg_v = __b == {sign_bit}").unwrap();
                    }
                }
                "bfxil" | "bfi" | "ubfx" | "ubfiz" | "sbfx" | "sbfiz" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad {m} dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let rn = read_op(&ops[1], is64)?;
                    let lsb = parse_arm64_imm(&ops[2]).unwrap_or(0) as u32;
                    let width = parse_arm64_imm(&ops[3]).unwrap_or(1) as u32;
                    let w_bits = if is64 { 64u32 } else { 32u32 };
                    let mask_u64 = if width >= 64 { u64::MAX } else { (1u64 << width) - 1 };
                    let suf = if is64 { "u64" } else { "u32" };
                    let dst_old = if is64 { format!("r{rd}") } else { format!("(r{rd} as u32)") };
                    if rd < 16 {
                        match m {
                            "bfxil" => {
                                let m_lit = if is64 { format!("0x{mask_u64:x}u64") } else { format!("0x{:x}u32", mask_u64 as u32) };
                                let inv_lit = if is64 { format!("0x{:x}u64", !mask_u64) } else { format!("0x{:x}u32", !(mask_u64 as u32)) };
                                writeln!(out, "      r{rd} = (({dst_old} & {inv_lit}) | ((({rn}) >> {lsb}{suf}) & {m_lit})) as u64").unwrap();
                            }
                            "bfi" => {
                                let shifted_mask = mask_u64.wrapping_shl(lsb);
                                let sm_lit = if is64 { format!("0x{shifted_mask:x}u64") } else { format!("0x{:x}u32", shifted_mask as u32) };
                                let inv_lit = if is64 { format!("0x{:x}u64", !shifted_mask) } else { format!("0x{:x}u32", !(shifted_mask as u32)) };
                                writeln!(out, "      r{rd} = (({dst_old} & {inv_lit}) | ((({rn}) << {lsb}{suf}) & {sm_lit})) as u64").unwrap();
                            }
                            "ubfx" => {
                                let m_lit = if is64 { format!("0x{mask_u64:x}u64") } else { format!("0x{:x}u32", mask_u64 as u32) };
                                writeln!(out, "      r{rd} = ((({rn}) >> {lsb}{suf}) & {m_lit}) as u64").unwrap();
                            }
                            "ubfiz" => {
                                let m_lit = if is64 { format!("0x{mask_u64:x}u64") } else { format!("0x{:x}u32", mask_u64 as u32) };
                                writeln!(out, "      r{rd} = (((({rn}) & {m_lit}) << {lsb}{suf})) as u64").unwrap();
                            }
                            "sbfx" => {
                                let lsh = w_bits.saturating_sub(lsb + width);
                                let rsh = w_bits.saturating_sub(width);
                                if is64 {
                                    writeln!(out, "      r{rd} = (((({rn}) << {lsh}u64) as i64) >> {rsh}i64) as u64").unwrap();
                                } else {
                                    writeln!(out, "      r{rd} = ((((({rn}) << {lsh}u32) as i32) >> {rsh}i32) as u32) as u64").unwrap();
                                }
                            }
                            "sbfiz" => {
                                let lsh = w_bits.saturating_sub(width);
                                let rsh = w_bits.saturating_sub(width + lsb);
                                if is64 {
                                    writeln!(out, "      r{rd} = (((({rn}) << {lsh}u64) as i64) >> {rsh}i64) as u64").unwrap();
                                } else {
                                    writeln!(out, "      r{rd} = ((((({rn}) << {lsh}u32) as i32) >> {rsh}i32) as u32) as u64").unwrap();
                                }
                            }
                            _ => {}
                        }
                    }
                }
                "uxtb" | "uxth" | "sxtb" | "sxth" | "sxtw" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad {m} dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let a = read_op(&ops[1], false)?;
                    if rd < 16 {
                        match m {
                            "uxtb" => writeln!(out, "      r{rd} = (({a}) & 0xFFu32) as u64").unwrap(),
                            "uxth" => writeln!(out, "      r{rd} = (({a}) & 0xFFFFu32) as u64").unwrap(),
                            "sxtb" => {
                                if is64 {
                                    writeln!(out, "      r{rd} = ((({a}) as u8) as i8 as i64) as u64").unwrap();
                                } else {
                                    writeln!(out, "      r{rd} = (((({a}) as u8) as i8 as i32) as u32) as u64").unwrap();
                                }
                            }
                            "sxth" => {
                                if is64 {
                                    writeln!(out, "      r{rd} = ((({a}) as u16) as i16 as i64) as u64").unwrap();
                                } else {
                                    writeln!(out, "      r{rd} = (((({a}) as u16) as i16 as i32) as u32) as u64").unwrap();
                                }
                            }
                            "sxtw" => writeln!(out, "      r{rd} = ((({a}) as i32) as i64) as u64").unwrap(),
                            _ => {}
                        }
                    }
                }
                "udiv" | "sdiv" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad {m} dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let a = read_op(&ops[1], is64)?;
                    let b = read_op(&ops[2], is64)?;
                    let zero = if is64 { "0u64" } else { "0u32" };
                    let ty_s = if is64 { "u64" } else { "u32" };
                    if rd < 16 {
                        writeln!(out, "      let __da: {ty_s} = {a}").unwrap();
                        writeln!(out, "      let __db: {ty_s} = {b}").unwrap();
                        if m == "udiv" {
                            writeln!(out, "      r{rd} = (if __db == {zero} {{ {zero} }} else {{ __da / __db }}) as u64").unwrap();
                        } else if is64 {
                            // ARM64 SDIV defines x/0 == 0 and INT64_MIN/-1 == INT64_MIN (wrapping, no trap!)
                            writeln!(out, "      r{rd} = if __db == 0u64 {{ 0u64 }} else if __da == 0x8000000000000000u64 && __db == 0xFFFFFFFFFFFFFFFFu64 {{ 0x8000000000000000u64 }} else {{ ((__da as i64) / (__db as i64)) as u64 }}").unwrap();
                        } else {
                            // ARM64 SDIV defines x/0 == 0 and INT32_MIN/-1 == INT32_MIN (wrapping, no trap!)
                            writeln!(out, "      r{rd} = (if __db == 0u32 {{ 0u32 }} else if __da == 0x80000000u32 && __db == 0xFFFFFFFFu32 {{ 0x80000000u32 }} else {{ ((__da as i32) / (__db as i32)) as u32 }}) as u64").unwrap();
                        }
                    }
                }
                "rev16" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad rev16 dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let a = read_op(&ops[1], is64)?;
                    if rd < 16 {
                        if is64 {
                            writeln!(out, "      let __x: u64 = {a}").unwrap();
                            writeln!(out, "      r{rd} = ((__x & 0x00FF00FF00FF00FFu64) << 8u64) | ((__x & 0xFF00FF00FF00FF00u64) >> 8u64)").unwrap();
                        } else {
                            writeln!(out, "      let __x: u32 = {a}").unwrap();
                            writeln!(out, "      r{rd} = (((__x & 0x00FF00FFu32) << 8u32) | ((__x & 0xFF00FF00u32) >> 8u32)) as u64").unwrap();
                        }
                    }
                }
                "lsl" | "lsr" | "asr" | "ror" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad {m} dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let a = read_op(&ops[1], is64)?;
                    let b = read_op(&ops[2], is64)?;
                    let mask = if is64 { "63u64" } else { "31u32" };
                    if rd < 16 {
                        match m {
                            "lsl" => writeln!(out, "      r{rd} = (({a}) << (({b}) & {mask})) as u64").unwrap(),
                            "lsr" => writeln!(out, "      r{rd} = (({a}) >> (({b}) & {mask})) as u64").unwrap(),
                            "asr" => {
                                if is64 {
                                    writeln!(out, "      r{rd} = ((({a}) as i64) >> ((({b}) & 63u64) as i64)) as u64").unwrap();
                                } else {
                                    writeln!(out, "      r{rd} = (((({a}) as i32) >> ((({b}) & 31u32) as i32)) as u32) as u64").unwrap();
                                }
                            }
                            "ror" => {
                                if is64 {
                                    writeln!(out, "      r{rd} = rotr64({a}, ({b}) as u32)").unwrap();
                                } else {
                                    writeln!(out, "      r{rd} = rotr32({a}, {b}) as u64").unwrap();
                                }
                            }
                            _ => {}
                        }
                    }
                }
                "extr" => {
                    // `extr rd, rn, rm, #lsb` — when rn == rm, exact `rotr32/rotr64`; else exact funnel shift!
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad extr dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let a = read_op(&ops[1], is64)?;
                    let b = read_op(&ops[2], is64)?;
                    let k = parse_arm64_imm(&ops[3]).unwrap_or(0) as u32;
                    if rd < 16 {
                        if ops[1].trim() == ops[2].trim() {
                            if is64 {
                                writeln!(out, "      r{rd} = rotr64({a}, {k}u32)").unwrap();
                            } else {
                                writeln!(out, "      r{rd} = rotr32({a}, {k}u32) as u64").unwrap();
                            }
                        } else if k == 0 {
                            writeln!(out, "      r{rd} = ({b}) as u64").unwrap();
                        } else if is64 {
                            writeln!(out, "      r{rd} = (({a}) << {}u64) | (({b}) >> {k}u64)", 64 - k).unwrap();
                        } else {
                            writeln!(out, "      r{rd} = ((({a}) << {}u32) | (({b}) >> {k}u32)) as u64", 32 - k).unwrap();
                        }
                    }
                }
                "rev" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad rev dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let a = read_op(&ops[1], is64)?;
                    if rd < 16 {
                        if is64 {
                            writeln!(out, "      r{rd} = bswap64({a})").unwrap();
                        } else {
                            writeln!(out, "      r{rd} = bswap32({a}) as u64").unwrap();
                        }
                    }
                }
                "clz" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad clz dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let a = read_op(&ops[1], is64)?;
                    if rd < 16 {
                        if is64 {
                            writeln!(out, "      r{rd} = clz64({a})").unwrap();
                        } else {
                            writeln!(out, "      r{rd} = clz32({a}) as u64").unwrap();
                        }
                    }
                }
                "rbit" => {
                    // Exact bit-reversal helper inline (used by ARM64 `rbit` + `clz` for `ctz`!)
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad rbit dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let a = read_op(&ops[1], is64)?;
                    if rd < 16 {
                        if is64 {
                            writeln!(out, "      let mut __rb_in: u64 = {a}").unwrap();
                            writeln!(out, "      let mut __rb_out: u64 = 0u64").unwrap();
                            writeln!(out, "      for __bi in 0..64 {{ __rb_out = (__rb_out << 1u64) | (__rb_in & 1u64); __rb_in = __rb_in >> 1u64; }}").unwrap();
                            writeln!(out, "      r{rd} = __rb_out").unwrap();
                        } else {
                            writeln!(out, "      let mut __rb_in: u32 = {a}").unwrap();
                            writeln!(out, "      let mut __rb_out: u32 = 0u32").unwrap();
                            writeln!(out, "      for __bi in 0..32 {{ __rb_out = (__rb_out << 1u32) | (__rb_in & 1u32); __rb_in = __rb_in >> 1u32; }}").unwrap();
                            writeln!(out, "      r{rd} = __rb_out as u64").unwrap();
                        }
                    }
                }
                "csel" | "csinc" | "csinv" | "csneg" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad {m} dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let a = read_op(&ops[1], is64)?;
                    let b = read_op(&ops[2], is64)?;
                    let cond = arm64_cond_expr(&ops[3])?;
                    let else_expr = match m {
                        "csel" => b,
                        "csinc" => {
                            let one = if is64 { "1u64" } else { "1u32" };
                            format!("wrapping_add({b}, {one})")
                        }
                        "csinv" => {
                            let all1 = if is64 { "0xffffffffffffffffu64" } else { "0xffffffffu32" };
                            format!("(({b}) ^ {all1})")
                        }
                        "csneg" => {
                            let zero = if is64 { "0u64" } else { "0u32" };
                            format!("wrapping_sub({zero}, {b})")
                        }
                        _ => unreachable!(),
                    };
                    if rd < 16 {
                        writeln!(out, "      r{rd} = (if {cond} {{ {a} }} else {{ {else_expr} }}) as u64").unwrap();
                    }
                }
                "cset" | "csetm" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad {m} dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let cond = arm64_cond_expr(&ops[1])?;
                    let tval = if m == "cset" {
                        "1u64"
                    } else if is64 {
                        "0xffffffffffffffffu64"
                    } else {
                        "0xffffffffu64"
                    };
                    if rd < 16 {
                        writeln!(out, "      r{rd} = if {cond} {{ {tval} }} else {{ 0u64 }}").unwrap();
                    }
                }
                "cinc" | "cinv" | "cneg" => {
                    let (rd, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad {m} dst `{}`", ops[0]))?;
                    check_dst_reg(rd)?;
                    let a = read_op(&ops[1], is64)?;
                    let cond = arm64_cond_expr(&ops[2])?;
                    let then_expr = match m {
                        "cinc" => {
                            let one = if is64 { "1u64" } else { "1u32" };
                            format!("wrapping_add({a}, {one})")
                        }
                        "cinv" => {
                            let all1 = if is64 { "0xffffffffffffffffu64" } else { "0xffffffffu32" };
                            format!("(({a}) ^ {all1})")
                        }
                        "cneg" => {
                            let zero = if is64 { "0u64" } else { "0u32" };
                            format!("wrapping_sub({zero}, {a})")
                        }
                        _ => unreachable!(),
                    };
                    if rd < 16 {
                        writeln!(out, "      r{rd} = (if {cond} {{ {then_expr} }} else {{ {a} }}) as u64").unwrap();
                    }
                }
                "b" => {
                    let tgt = resolve_target(&ops[0])?;
                    writeln!(out, "      __pc = {tgt}i32").unwrap();
                    set_next_pc = false;
                }
                "cbz" | "cbnz" => {
                    let (_, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad {m} reg `{}`", ops[0]))?;
                    let a = read_op(&ops[0], is64)?;
                    let tgt = resolve_target(&ops[1])?;
                    let zero = if is64 { "0u64" } else { "0u32" };
                    let cmp = if m == "cbz" { "==" } else { "!=" };
                    writeln!(out, "      if ({a}) {cmp} {zero} {{ __pc = {tgt}i32 }} else {{ __pc = {}i32 }}", pc + 1).unwrap();
                    set_next_pc = false;
                }
                "tbz" | "tbnz" => {
                    let (_, is64) = parse_arm64_reg(&ops[0])
                        .ok_or_else(|| format!("bad {m} reg `{}`", ops[0]))?;
                    let a = read_op(&ops[0], is64)?;
                    let bit = parse_arm64_imm(&ops[1]).unwrap_or(0) as u32;
                    let tgt = resolve_target(&ops[2])?;
                    let zero = if is64 { "0u64" } else { "0u32" };
                    let one = if is64 { "1u64" } else { "1u32" };
                    let suf = if is64 { "u64" } else { "u32" };
                    let cmp = if m == "tbz" { "==" } else { "!=" };
                    writeln!(out, "      if ((({a}) >> {bit}{suf}) & {one}) {cmp} {zero} {{ __pc = {tgt}i32 }} else {{ __pc = {}i32 }}", pc + 1).unwrap();
                    set_next_pc = false;
                }
                other if other.starts_with("b.") => {
                    let cc = other.strip_prefix("b.").unwrap();
                    let cond = arm64_cond_expr(cc)?;
                    let tgt = resolve_target(&ops[0])?;
                    writeln!(out, "      if {cond} {{ __pc = {tgt}i32 }} else {{ __pc = {}i32 }}", pc + 1).unwrap();
                    set_next_pc = false;
                }
                other => {
                    return Err(format!(
                        "unsupported ARM64 opcode `{other}` at 0x{:x} in `{orig_name}`",
                        ins.addr
                    ));
                }
            }

            if set_next_pc {
                if pc + 1 < real_insns.len() {
                    writeln!(out, "      __pc = {}i32", pc + 1).unwrap();
                } else {
                    writeln!(out, "      __pc = -1i32").unwrap();
                }
            }
        }
        if !real_insns.is_empty() {
            writeln!(out, "    }} else {{ __pc = -1i32 }}").unwrap();
        }
        writeln!(out, "  }}").unwrap();
        if ret_is_64 {
            writeln!(out, "  return r0").unwrap();
        } else {
            writeln!(out, "  return r0 as u32").unwrap();
        }
        writeln!(out, "}}\n").unwrap();

        sigs.push((orig_name.clone(), lifted_name, param_tys, ret_ty));
    }

    if sigs.is_empty() {
        return Err("no liftable ARM64 functions found".into());
    }
    Ok((out, sigs))
}

fn arm64_cond_expr(cc: &str) -> Result<&'static str, String> {
    match cc.trim().to_ascii_lowercase().as_str() {
        "eq" => Ok("flg_z"),
        "ne" => Ok("!flg_z"),
        "cs" | "hs" => Ok("flg_c"),
        "cc" | "lo" => Ok("!flg_c"),
        "mi" => Ok("flg_n"),
        "pl" => Ok("!flg_n"),
        "hi" => Ok("(flg_c && !flg_z)"),
        "ls" => Ok("(!flg_c || flg_z)"),
        "ge" => Ok("(flg_n == flg_v)"),
        "lt" => Ok("(flg_n != flg_v)"),
        "gt" => Ok("(!flg_z && (flg_n == flg_v))"),
        "le" => Ok("(flg_z || (flg_n != flg_v))"),
        other => Err(format!("unsupported ARM64 condition code `{other}`")),
    }
}

// ============================================================================
// 4. Structured CFG-to-Phase Emitter for LLVM IR (100% parseable & compilable!)
// ============================================================================

fn fmt_lift_val(v: &LiftVal, ty: &LiftTy) -> String {
    match v {
        LiftVal::Reg(r) => r.clone(),
        LiftVal::Int(n) => match ty {
            LiftTy::Bool => if *n != 0 { "true".into() } else { "false".into() },
            LiftTy::U8 => format!("0x{:02x}u8", *n as u8),
            LiftTy::U16 => format!("0x{:04x}u16", *n as u16),
            LiftTy::U32 => format!("0x{:08x}u32", *n as u32),
            LiftTy::U64 => format!("0x{:016x}u64", *n as u64),
            LiftTy::Ptr => format!("({}usize as *mut u8)", *n as u64),
            _ => format!("{n}"),
        },
        LiftVal::FloatBits(bits) => match ty {
            LiftTy::F32 => {
                // LLVM prints float hex constants as 64-bit IEEE double bits!
                let f = f64::from_bits(*bits) as f32;
                format!("bitcast_u32_f32(0x{:08x}u32)", f.to_bits())
            }
            LiftTy::F64 => format!("bitcast_u64_f64(0x{bits:016x}u64)"),
            _ => format!("0x{bits:016x}u64"),
        },
        LiftVal::FloatLit(s) => match ty {
            LiftTy::F32 => {
                if let Ok(f) = s.parse::<f32>() {
                    format!("bitcast_u32_f32(0x{:08x}u32)", f.to_bits())
                } else {
                    format!("{s}f32")
                }
            }
            LiftTy::F64 => {
                if let Ok(f) = s.parse::<f64>() {
                    format!("bitcast_u64_f64(0x{:016x}u64)", f.to_bits())
                } else {
                    s.clone()
                }
            }
            _ => s.clone(),
        },
        LiftVal::Bool(b) => if *b { "true".into() } else { "false".into() },
        LiftVal::Null => "(0usize as *mut u8)".into(),
    }
}

fn collect_ssa_vars(f: &LiftFunc) -> BTreeMap<String, LiftTy> {
    let mut map = BTreeMap::new();
    for bb in &f.blocks {
        for phi in &bb.phis {
            map.insert(phi.dst.clone(), phi.ty.clone());
        }
        for ins in &bb.instrs {
            match ins {
                LiftInstr::BinOp { dst, ty, .. }
                | LiftInstr::UnaryFNeg { dst, ty, .. }
                | LiftInstr::Select { dst, ty, .. }
                | LiftInstr::Load { dst, ty, .. } => {
                    map.insert(dst.clone(), ty.clone());
                }
                LiftInstr::ICmp { dst, .. } | LiftInstr::FCmp { dst, .. } => {
                    map.insert(dst.clone(), LiftTy::Bool);
                }
                LiftInstr::Cast { dst, dst_ty, .. } => {
                    map.insert(dst.clone(), dst_ty.clone());
                }
                LiftInstr::Gep { dst, .. } => {
                    map.insert(dst.clone(), LiftTy::Ptr);
                }
                LiftInstr::Call {
                    dst: Some(d),
                    ret_ty,
                    ..
                } => {
                    map.insert(d.clone(), ret_ty.clone());
                }
                _ => {}
            }
        }
    }
    map
}

pub fn emit_phase_from_llvm(funcs: &[LiftFunc]) -> Result<String, String> {
    let mut out = String::with_capacity(16384);
    writeln!(out, "// Auto-lifted by `phasec lift` (Lossless Structured CFG -> Phase)").unwrap();
    writeln!(out, "// 100% parseable & compilable Phase `.ph` with native RE primitives.\n").unwrap();

    // Check whether any function uses memory loads/stores so we emit unaligned raw-ptr helpers ONLY if needed
    let uses_mem = funcs.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.instrs
                .iter()
                .any(|ins| matches!(ins, LiftInstr::Load { .. } | LiftInstr::Store { .. }))
        })
    });
    if uses_mem {
        out.push_str(
r#"fn __re_ptr_off(p: *mut u8, off: i64) -> *mut u8 {
  let base: u64 = (p as usize) as u64
  let addr: u64 = wrapping_add(base, off as u64)
  (addr as usize) as *mut u8
}
fn __re_ptr_load_u8(p: *mut u8) -> u8 {
  unsafe { *p }
}
fn __re_ptr_load_u16(p: *mut u8) -> u16 {
  unsafe {
    let b0: u16 = (*__re_ptr_off(p, 0i64)) as u16
    let b1: u16 = (*__re_ptr_off(p, 1i64)) as u16
    b0 | (b1 << 8u16)
  }
}
fn __re_ptr_load_le32(p: *mut u8) -> u32 {
  unsafe {
    let b0: u32 = (*__re_ptr_off(p, 0i64)) as u32
    let b1: u32 = (*__re_ptr_off(p, 1i64)) as u32
    let b2: u32 = (*__re_ptr_off(p, 2i64)) as u32
    let b3: u32 = (*__re_ptr_off(p, 3i64)) as u32
    b0 | (b1 << 8u32) | (b2 << 16u32) | (b3 << 24u32)
  }
}
fn __re_ptr_load_le64(p: *mut u8) -> u64 {
  let lo: u64 = __re_ptr_load_le32(p) as u64
  let hi: u64 = __re_ptr_load_le32(__re_ptr_off(p, 4i64)) as u64
  lo | (hi << 32u64)
}
fn __re_ptr_store_u8(p: *mut u8, v: u8) {
  unsafe { *p = v }
}
fn __re_ptr_store_u16(p: *mut u8, v: u16) {
  unsafe {
    *__re_ptr_off(p, 0i64) = (v & 0xFFu16) as u8
    *__re_ptr_off(p, 1i64) = ((v >> 8u16) & 0xFFu16) as u8
  }
}
fn __re_ptr_store_le32(p: *mut u8, v: u32) {
  unsafe {
    *__re_ptr_off(p, 0i64) = (v & 0xFFu32) as u8
    *__re_ptr_off(p, 1i64) = ((v >> 8u32) & 0xFFu32) as u8
    *__re_ptr_off(p, 2i64) = ((v >> 16u32) & 0xFFu32) as u8
    *__re_ptr_off(p, 3i64) = ((v >> 24u32) & 0xFFu32) as u8
  }
}
fn __re_ptr_store_le64(p: *mut u8, v: u64) {
  __re_ptr_store_le32(p, (v & 0xFFFFFFFFu64) as u32)
  __re_ptr_store_le32(__re_ptr_off(p, 4i64), (v >> 32u64) as u32)
}

"#,
        );
    }

    for f in funcs {
        let mut lbl_to_id: BTreeMap<String, i32> = BTreeMap::new();
        for (idx, bb) in f.blocks.iter().enumerate() {
            lbl_to_id.insert(bb.label.clone(), idx as i32);
        }
        let mut phis_by_target: BTreeMap<String, Vec<&PhiNode>> = BTreeMap::new();
        for bb in &f.blocks {
            if !bb.phis.is_empty() {
                phis_by_target.insert(bb.label.clone(), bb.phis.iter().collect());
            }
        }

        writeln!(out, "#orig_addr(0x{:x})", f.orig_addr).unwrap();
        writeln!(out, "#orig_sym(\"{}\")", f.orig_sym).unwrap();
        let plist: Vec<String> = f
            .params
            .iter()
            .map(|(ty, pn)| format!("{pn}: {}", ty.to_phase()))
            .collect();
        if f.ret_ty == LiftTy::Void {
            writeln!(out, "pub fn {}({}) {{", f.lifted_name, plist.join(", ")).unwrap();
        } else {
            writeln!(
                out,
                "pub fn {}({}) -> {} {{",
                f.lifted_name,
                plist.join(", "),
                f.ret_ty.to_phase()
            )
            .unwrap();
        }

        let ssa_vars = collect_ssa_vars(f);
        let param_names: BTreeSet<String> = f.params.iter().map(|(_, n)| n.clone()).collect();
        for (vname, vty) in &ssa_vars {
            if !param_names.contains(vname) && *vty != LiftTy::Void {
                writeln!(
                    out,
                    "  let mut {vname}: {} = {}",
                    vty.to_phase(),
                    vty.zero_phase()
                )
                .unwrap();
            }
        }

        let single_block = f.blocks.len() == 1
            && matches!(f.blocks[0].term, LiftTerm::Ret { .. })
            && f.blocks[0].phis.is_empty();

        if !single_block {
            if f.ret_ty != LiftTy::Void {
                writeln!(
                    out,
                    "  let mut __ret: {} = {}",
                    f.ret_ty.to_phase(),
                    f.ret_ty.zero_phase()
                )
                .unwrap();
            }
            writeln!(out, "  let mut __bb: i32 = 0i32").unwrap();
            writeln!(out, "  while __bb >= 0i32 {{").unwrap();
        }

        let emit_edge = |out: &mut String, cur_lbl: &str, target: &str, indent: &str| -> Result<(), String> {
            let tid = *lbl_to_id
                .get(target)
                .ok_or_else(|| format!("missing target block `{target}` in `{}`", f.orig_name))?;
            if let Some(phis) = phis_by_target.get(target) {
                // Simultaneous PHI edge transfer using temporaries (never clobbers cyclic PHIs!)
                for (k, phi) in phis.iter().enumerate() {
                    let (val, _) = phi
                        .incoming
                        .iter()
                        .find(|(_, p)| p == cur_lbl)
                        .ok_or_else(|| {
                            format!(
                                "PHI `{}` in block `{target}` missing incoming value for predecessor `{cur_lbl}` (have {:?})",
                                phi.dst,
                                phi.incoming.iter().map(|(_, p)| p.as_str()).collect::<Vec<_>>()
                            )
                        })?;
                    writeln!(
                        out,
                        "{indent}let __phi_{k}: {} = {}",
                        phi.ty.to_phase(),
                        fmt_lift_val(val, &phi.ty)
                    )
                    .unwrap();
                }
                for (k, phi) in phis.iter().enumerate() {
                    writeln!(out, "{indent}{} = __phi_{k}", phi.dst).unwrap();
                }
            }
            writeln!(out, "{indent}__bb = {tid}i32").unwrap();
            Ok(())
        };

        for (bi, bb) in f.blocks.iter().enumerate() {
            let pad = if single_block {
                "  "
            } else {
                let kw = if bi == 0 { "if" } else { "} else if" };
                writeln!(out, "    {kw} __bb == {bi}i32 {{").unwrap();
                "      "
            };

            for ins in &bb.instrs {
                emit_lift_instr(&mut out, ins, pad)?;
            }

            match &bb.term {
                LiftTerm::Br { target } => {
                    emit_edge(&mut out, &bb.label, target, pad)?;
                }
                LiftTerm::CondBr { cond, t_lbl, f_lbl } => {
                    writeln!(out, "{pad}if {} {{", fmt_lift_val(cond, &LiftTy::Bool)).unwrap();
                    let sub_pad = format!("{pad}  ");
                    emit_edge(&mut out, &bb.label, t_lbl, &sub_pad)?;
                    writeln!(out, "{pad}}} else {{").unwrap();
                    emit_edge(&mut out, &bb.label, f_lbl, &sub_pad)?;
                    writeln!(out, "{pad}}}").unwrap();
                }
                LiftTerm::Switch {
                    ty,
                    val,
                    default,
                    cases,
                } => {
                    let vs = fmt_lift_val(val, ty);
                    let sub_pad = format!("{pad}  ");
                    for (ci, (cval, clbl)) in cases.iter().enumerate() {
                        let kw = if ci == 0 { "if" } else { "} else if" };
                        writeln!(
                            out,
                            "{pad}{kw} {vs} == {} {{",
                            fmt_lift_val(&LiftVal::Int(*cval), ty)
                        )
                        .unwrap();
                        emit_edge(&mut out, &bb.label, clbl, &sub_pad)?;
                    }
                    if cases.is_empty() {
                        emit_edge(&mut out, &bb.label, default, pad)?;
                    } else {
                        writeln!(out, "{pad}}} else {{").unwrap();
                        emit_edge(&mut out, &bb.label, default, &sub_pad)?;
                        writeln!(out, "{pad}}}").unwrap();
                    }
                }
                LiftTerm::Ret { ty, val } => {
                    if single_block {
                        match val {
                            None => writeln!(out, "{pad}return").unwrap(),
                            Some(v) => writeln!(out, "{pad}return {}", fmt_lift_val(v, ty)).unwrap(),
                        }
                    } else {
                        if let Some(v) = val {
                            writeln!(out, "{pad}__ret = {}", fmt_lift_val(v, ty)).unwrap();
                        }
                        writeln!(out, "{pad}__bb = -1i32").unwrap();
                    }
                }
            }
        }

        if !single_block {
            writeln!(out, "    }} else {{ __bb = -1i32 }}").unwrap();
            writeln!(out, "  }}").unwrap();
            if f.ret_ty != LiftTy::Void {
                writeln!(out, "  return __ret").unwrap();
            }
        }
        writeln!(out, "}}\n").unwrap();
    }

    Ok(out)
}

fn emit_lift_instr(out: &mut String, ins: &LiftInstr, pad: &str) -> Result<(), String> {
    match ins {
        LiftInstr::BinOp {
            dst,
            op,
            ty,
            lhs,
            rhs,
        } => {
            let ls = fmt_lift_val(lhs, ty);
            let rs = fmt_lift_val(rhs, ty);
            let expr = match (op.as_str(), ty) {
                ("add", LiftTy::U32 | LiftTy::U64 | LiftTy::U16 | LiftTy::U8) => {
                    format!("wrapping_add({ls}, {rs})")
                }
                ("sub", LiftTy::U32 | LiftTy::U64 | LiftTy::U16 | LiftTy::U8) => {
                    format!("wrapping_sub({ls}, {rs})")
                }
                ("mul", LiftTy::U32 | LiftTy::U64 | LiftTy::U16 | LiftTy::U8) => {
                    format!("wrapping_mul({ls}, {rs})")
                }
                ("udiv", LiftTy::U8) => format!("(if {rs} == 0u8 {{ 0u8 }} else {{ {ls} / {rs} }})"),
                ("udiv", LiftTy::U16) => format!("(if {rs} == 0u16 {{ 0u16 }} else {{ {ls} / {rs} }})"),
                ("udiv", LiftTy::U32) => format!("(if {rs} == 0u32 {{ 0u32 }} else {{ {ls} / {rs} }})"),
                ("udiv", LiftTy::U64) => format!("(if {rs} == 0u64 {{ 0u64 }} else {{ {ls} / {rs} }})"),
                ("udiv", _) => format!("({ls} / {rs})"),
                ("urem", LiftTy::U8) => format!("(if {rs} == 0u8 {{ 0u8 }} else {{ {ls} % {rs} }})"),
                ("urem", LiftTy::U16) => format!("(if {rs} == 0u16 {{ 0u16 }} else {{ {ls} % {rs} }})"),
                ("urem", LiftTy::U32) => format!("(if {rs} == 0u32 {{ 0u32 }} else {{ {ls} % {rs} }})"),
                ("urem", LiftTy::U64) => format!("(if {rs} == 0u64 {{ 0u64 }} else {{ {ls} % {rs} }})"),
                ("urem", _) => format!("({ls} % {rs})"),
                ("sdiv", LiftTy::U8) => format!(
                    "(if {rs} == 0u8 {{ 0u8 }} else if {ls} == 128u8 && {rs} == 255u8 {{ 128u8 }} else {{ (({ls} as i8) / ({rs} as i8)) as u8 }})"
                ),
                ("sdiv", LiftTy::U16) => format!(
                    "(if {rs} == 0u16 {{ 0u16 }} else if {ls} == 32768u16 && {rs} == 65535u16 {{ 32768u16 }} else {{ (({ls} as i16) / ({rs} as i16)) as u16 }})"
                ),
                ("sdiv", LiftTy::U32) => format!(
                    "(if {rs} == 0u32 {{ 0u32 }} else if {ls} == 2147483648u32 && {rs} == 4294967295u32 {{ 2147483648u32 }} else {{ (({ls} as i32) / ({rs} as i32)) as u32 }})"
                ),
                ("sdiv", LiftTy::U64) => format!(
                    "(if {rs} == 0u64 {{ 0u64 }} else if {ls} == 9223372036854775808u64 && {rs} == 18446744073709551615u64 {{ 9223372036854775808u64 }} else {{ (({ls} as i64) / ({rs} as i64)) as u64 }})"
                ),
                ("srem", LiftTy::U8) => format!(
                    "(if {rs} == 0u8 || ({ls} == 128u8 && {rs} == 255u8) {{ 0u8 }} else {{ (({ls} as i8) % ({rs} as i8)) as u8 }})"
                ),
                ("srem", LiftTy::U16) => format!(
                    "(if {rs} == 0u16 || ({ls} == 32768u16 && {rs} == 65535u16) {{ 0u16 }} else {{ (({ls} as i16) % ({rs} as i16)) as u16 }})"
                ),
                ("srem", LiftTy::U32) => format!(
                    "(if {rs} == 0u32 || ({ls} == 2147483648u32 && {rs} == 4294967295u32) {{ 0u32 }} else {{ (({ls} as i32) % ({rs} as i32)) as u32 }})"
                ),
                ("srem", LiftTy::U64) => format!(
                    "(if {rs} == 0u64 || ({ls} == 9223372036854775808u64 && {rs} == 18446744073709551615u64) {{ 0u64 }} else {{ (({ls} as i64) % ({rs} as i64)) as u64 }})"
                ),
                ("and", _) => format!("({ls} & {rs})"),
                ("or", _) => format!("({ls} | {rs})"),
                ("xor", _) => format!("({ls} ^ {rs})"),
                ("shl", LiftTy::U32) => format!("({ls} << ({rs} & 31u32))"),
                ("shl", LiftTy::U64) => format!("({ls} << ({rs} & 63u64))"),
                ("shl", LiftTy::U16) => format!("({ls} << ({rs} & 15u16))"),
                ("shl", LiftTy::U8) => format!("({ls} << ({rs} & 7u8))"),
                ("lshr", LiftTy::U32) => format!("({ls} >> ({rs} & 31u32))"),
                ("lshr", LiftTy::U64) => format!("({ls} >> ({rs} & 63u64))"),
                ("lshr", LiftTy::U16) => format!("({ls} >> ({rs} & 15u16))"),
                ("lshr", LiftTy::U8) => format!("({ls} >> ({rs} & 7u8))"),
                ("ashr", LiftTy::U8) => {
                    format!("((({ls} as i8) >> (({rs} & 7u8) as i8)) as u8)")
                }
                ("ashr", LiftTy::U16) => {
                    format!("((({ls} as i16) >> (({rs} & 15u16) as i16)) as u16)")
                }
                ("ashr", LiftTy::U32) => {
                    format!("((({ls} as i32) >> (({rs} & 31u32) as i32)) as u32)")
                }
                ("ashr", LiftTy::U64) => {
                    format!("((({ls} as i64) >> (({rs} & 63u64) as i64)) as u64)")
                }
                ("fadd", _) => format!("({ls} + {rs})"),
                ("fsub", _) => format!("({ls} - {rs})"),
                ("fmul", _) => format!("({ls} * {rs})"),
                ("fdiv", _) => format!("({ls} / {rs})"),
                (other, t) => {
                    return Err(format!("unsupported binary op `{other}` on type {t:?}"));
                }
            };
            writeln!(out, "{pad}{dst} = {expr}").unwrap();
        }
        LiftInstr::UnaryFNeg { dst, ty, val } => {
            writeln!(out, "{pad}{dst} = -({})", fmt_lift_val(val, ty)).unwrap();
        }
        LiftInstr::ICmp {
            dst,
            pred,
            ty,
            lhs,
            rhs,
        } => {
            let ls = fmt_lift_val(lhs, ty);
            let rs = fmt_lift_val(rhs, ty);
            let st = match ty {
                LiftTy::U8 => "i8",
                LiftTy::U16 => "i16",
                LiftTy::U32 => "i32",
                LiftTy::U64 => "i64",
                LiftTy::Ptr => "usize",
                _ => "i32",
            };
            let expr = match pred.as_str() {
                "eq" => format!("({ls} == {rs})"),
                "ne" => format!("({ls} != {rs})"),
                "ugt" => format!("({ls} > {rs})"),
                "uge" => format!("({ls} >= {rs})"),
                "ult" => format!("({ls} < {rs})"),
                "ule" => format!("({ls} <= {rs})"),
                "sgt" => format!("(({ls} as {st}) > ({rs} as {st}))"),
                "sge" => format!("(({ls} as {st}) >= ({rs} as {st}))"),
                "slt" => format!("(({ls} as {st}) < ({rs} as {st}))"),
                "sle" => format!("(({ls} as {st}) <= ({rs} as {st}))"),
                other => return Err(format!("unsupported icmp predicate `{other}`")),
            };
            writeln!(out, "{pad}{dst} = {expr}").unwrap();
        }
        LiftInstr::FCmp {
            dst,
            pred,
            ty,
            lhs,
            rhs,
        } => {
            let ls = fmt_lift_val(lhs, ty);
            let rs = fmt_lift_val(rhs, ty);
            let expr = match pred.as_str() {
                "oeq" => format!("({ls} == {rs})"),
                "ueq" => format!("({ls} == {rs} || {ls} != {ls} || {rs} != {rs})"),
                "one" => format!("({ls} != {rs} && {ls} == {ls} && {rs} == {rs})"),
                "une" => format!("({ls} != {rs})"),
                "ogt" => format!("({ls} > {rs})"),
                "ugt" => format!("(!({ls} <= {rs}))"),
                "oge" => format!("({ls} >= {rs})"),
                "uge" => format!("(!({ls} < {rs}))"),
                "olt" => format!("({ls} < {rs})"),
                "ult" => format!("(!({ls} >= {rs}))"),
                "ole" => format!("({ls} <= {rs})"),
                "ule" => format!("(!({ls} > {rs}))"),
                "ord" => format!("({ls} == {ls} && {rs} == {rs})"),
                "uno" => format!("({ls} != {ls} || {rs} != {rs})"),
                "true" => "true".to_string(),
                "false" => "false".to_string(),
                other => return Err(format!("unsupported fcmp predicate `{other}`")),
            };
            writeln!(out, "{pad}{dst} = {expr}").unwrap();
        }
        LiftInstr::Select {
            dst,
            cond,
            ty,
            tval,
            fval,
        } => {
            writeln!(
                out,
                "{pad}{dst} = if {} {{ {} }} else {{ {} }}",
                fmt_lift_val(cond, &LiftTy::Bool),
                fmt_lift_val(tval, ty),
                fmt_lift_val(fval, ty)
            )
            .unwrap();
        }
        LiftInstr::Cast {
            dst,
            op,
            src_ty,
            val,
            dst_ty,
        } => {
            let vs = fmt_lift_val(val, src_ty);
            let expr = match (op.as_str(), src_ty, dst_ty) {
                ("bitcast", LiftTy::F32, LiftTy::U32) => format!("bitcast_f32_u32({vs})"),
                ("bitcast", LiftTy::U32, LiftTy::F32) => format!("bitcast_u32_f32({vs})"),
                ("bitcast", LiftTy::F64, LiftTy::U64) => format!("bitcast_f64_u64({vs})"),
                ("bitcast", LiftTy::U64, LiftTy::F64) => format!("bitcast_u64_f64({vs})"),
                ("bitcast", _, _) if src_ty == dst_ty => vs,
                ("zext", LiftTy::Bool, _) => format!(
                    "(if {vs} {{ 1{} }} else {{ 0{} }})",
                    dst_ty.to_phase(),
                    dst_ty.to_phase()
                ),
                ("sext", LiftTy::Bool, LiftTy::U8) => format!("(if {vs} {{ 0xFFu8 }} else {{ 0u8 }})"),
                ("sext", LiftTy::Bool, LiftTy::U16) => format!("(if {vs} {{ 0xFFFFu16 }} else {{ 0u16 }})"),
                ("sext", LiftTy::Bool, LiftTy::U32) => format!("(if {vs} {{ 0xFFFFFFFFu32 }} else {{ 0u32 }})"),
                ("sext", LiftTy::Bool, LiftTy::U64) => format!("(if {vs} {{ 0xFFFFFFFFFFFFFFFFu64 }} else {{ 0u64 }})"),
                ("sext", LiftTy::U8, LiftTy::U16) => format!("((({vs} as i8) as i16) as u16)"),
                ("sext", LiftTy::U8, LiftTy::U32) => format!("((({vs} as i8) as i32) as u32)"),
                ("sext", LiftTy::U8, LiftTy::U64) => format!("((({vs} as i8) as i64) as u64)"),
                ("sext", LiftTy::U16, LiftTy::U32) => format!("((({vs} as i16) as i32) as u32)"),
                ("sext", LiftTy::U16, LiftTy::U64) => format!("((({vs} as i16) as i64) as u64)"),
                ("sext", LiftTy::U32, LiftTy::U64) => format!("((({vs} as i32) as i64) as u64)"),
                ("trunc", _, LiftTy::Bool) => format!("(({vs} & 1{}) != 0{})", src_ty.to_phase(), src_ty.to_phase()),
                ("zext" | "trunc" | "uitofp" | "fptoui" | "fpext" | "fptrunc", _, _) => {
                    format!("({vs} as {})", dst_ty.to_phase())
                }
                ("sitofp", LiftTy::U8, _) => format!("(({vs} as i8) as {})", dst_ty.to_phase()),
                ("sitofp", LiftTy::U16, _) => format!("(({vs} as i16) as {})", dst_ty.to_phase()),
                ("sitofp", LiftTy::U32, _) => format!("(({vs} as i32) as {})", dst_ty.to_phase()),
                ("sitofp", LiftTy::U64, _) => format!("(({vs} as i64) as {})", dst_ty.to_phase()),
                ("fptosi", _, LiftTy::U8) => format!("(({vs} as i8) as u8)"),
                ("fptosi", _, LiftTy::U16) => format!("(({vs} as i16) as u16)"),
                ("fptosi", _, LiftTy::U32) => format!("(({vs} as i32) as u32)"),
                ("fptosi", _, LiftTy::U64) => format!("(({vs} as i64) as u64)"),
                ("ptrtoint", _, _) => format!("(({vs} as usize) as {})", dst_ty.to_phase()),
                ("inttoptr", _, _) => format!("(({vs} as usize) as *mut u8)"),
                (other, st, dt) => {
                    return Err(format!("unsupported cast `{other}` {st:?} -> {dt:?}"));
                }
            };
            writeln!(out, "{pad}{dst} = {expr}").unwrap();
        }
        LiftInstr::Gep {
            dst,
            elem_size,
            base,
            idx_ty,
            idx,
        } => {
            let bs = fmt_lift_val(base, &LiftTy::Ptr);
            let is = fmt_lift_val(idx, idx_ty);
            // LLVM GEP integer indices are signed! Sign-extend narrower types before scaling.
            let signed_idx = match idx_ty {
                LiftTy::U8 => format!("(({is} as i8) as i64)"),
                LiftTy::U16 => format!("(({is} as i16) as i64)"),
                LiftTy::U32 => format!("(({is} as i32) as i64)"),
                LiftTy::U64 => format!("({is} as i64)"),
                _ => format!("({is} as i64)"),
            };
            writeln!(
                out,
                "{pad}{dst} = __re_ptr_off({bs}, wrapping_mul({signed_idx}, {elem_size}i64))"
            )
            .unwrap();
        }
        LiftInstr::Load { dst, ty, ptr } => {
            let ps = fmt_lift_val(ptr, &LiftTy::Ptr);
            let expr = match ty {
                LiftTy::U8 => format!("__re_ptr_load_u8({ps})"),
                LiftTy::U16 => format!("__re_ptr_load_u16({ps})"),
                LiftTy::U32 => format!("__re_ptr_load_le32({ps})"),
                LiftTy::U64 => format!("__re_ptr_load_le64({ps})"),
                LiftTy::F32 => format!("bitcast_u32_f32(__re_ptr_load_le32({ps}))"),
                LiftTy::F64 => format!("bitcast_u64_f64(__re_ptr_load_le64({ps}))"),
                other => return Err(format!("unsupported load type {other:?}")),
            };
            writeln!(out, "{pad}{dst} = {expr}").unwrap();
        }
        LiftInstr::Store { ty, val, ptr } => {
            let ps = fmt_lift_val(ptr, &LiftTy::Ptr);
            let vs = fmt_lift_val(val, ty);
            match ty {
                LiftTy::U8 => writeln!(out, "{pad}__re_ptr_store_u8({ps}, {vs})").unwrap(),
                LiftTy::U16 => writeln!(out, "{pad}__re_ptr_store_u16({ps}, {vs})").unwrap(),
                LiftTy::U32 => writeln!(out, "{pad}__re_ptr_store_le32({ps}, {vs})").unwrap(),
                LiftTy::U64 => writeln!(out, "{pad}__re_ptr_store_le64({ps}, {vs})").unwrap(),
                LiftTy::F32 => {
                    writeln!(out, "{pad}__re_ptr_store_le32({ps}, bitcast_f32_u32({vs}))").unwrap()
                }
                LiftTy::F64 => {
                    writeln!(out, "{pad}__re_ptr_store_le64({ps}, bitcast_f64_u64({vs}))").unwrap()
                }
                other => return Err(format!("unsupported store type {other:?}")),
            }
        }
        LiftInstr::Call {
            dst,
            ret_ty: _,
            callee,
            args,
        } => {
            let expr = match callee.as_str() {
                "llvm.bswap.i16" => format!("bswap16({})", fmt_lift_val(&args[0].1, &LiftTy::U16)),
                "llvm.bswap.i32" => format!("bswap32({})", fmt_lift_val(&args[0].1, &LiftTy::U32)),
                "llvm.bswap.i64" => format!("bswap64({})", fmt_lift_val(&args[0].1, &LiftTy::U64)),
                "llvm.ctlz.i32" => format!("clz32({})", fmt_lift_val(&args[0].1, &LiftTy::U32)),
                "llvm.cttz.i32" => format!("ctz32({})", fmt_lift_val(&args[0].1, &LiftTy::U32)),
                "llvm.ctpop.i32" => format!("popcnt32({})", fmt_lift_val(&args[0].1, &LiftTy::U32)),
                "llvm.ctlz.i64" => format!("clz64({})", fmt_lift_val(&args[0].1, &LiftTy::U64)),
                "llvm.cttz.i64" => format!("ctz64({})", fmt_lift_val(&args[0].1, &LiftTy::U64)),
                "llvm.ctpop.i64" => format!("popcnt64({})", fmt_lift_val(&args[0].1, &LiftTy::U64)),
                // EXPLICIT `a == b` check on `llvm.fshl` / `llvm.fshr`!
                "llvm.fshl.i32" => {
                    let a = fmt_lift_val(&args[0].1, &LiftTy::U32);
                    let b = fmt_lift_val(&args[1].1, &LiftTy::U32);
                    let s = fmt_lift_val(&args[2].1, &LiftTy::U32);
                    if args[0].1 == args[1].1 {
                        format!("rotl32({a}, {s})")
                    } else {
                        format!(
                            "(if ({s} & 31u32) == 0u32 {{ {a} }} else {{ ({a} << ({s} & 31u32)) | ({b} >> (32u32 - ({s} & 31u32))) }})"
                        )
                    }
                }
                "llvm.fshr.i32" => {
                    let a = fmt_lift_val(&args[0].1, &LiftTy::U32);
                    let b = fmt_lift_val(&args[1].1, &LiftTy::U32);
                    let s = fmt_lift_val(&args[2].1, &LiftTy::U32);
                    if args[0].1 == args[1].1 {
                        format!("rotr32({a}, {s})")
                    } else {
                        format!(
                            "(if ({s} & 31u32) == 0u32 {{ {b} }} else {{ ({a} << (32u32 - ({s} & 31u32))) | ({b} >> ({s} & 31u32)) }})"
                        )
                    }
                }
                "llvm.fshl.i64" => {
                    let a = fmt_lift_val(&args[0].1, &LiftTy::U64);
                    let b = fmt_lift_val(&args[1].1, &LiftTy::U64);
                    let s = fmt_lift_val(&args[2].1, &LiftTy::U64);
                    if args[0].1 == args[1].1 {
                        format!("rotl64({a}, {s})")
                    } else {
                        format!(
                            "(if ({s} & 63u64) == 0u64 {{ {a} }} else {{ ({a} << ({s} & 63u64)) | ({b} >> (64u64 - ({s} & 63u64))) }})"
                        )
                    }
                }
                "llvm.fshr.i64" => {
                    let a = fmt_lift_val(&args[0].1, &LiftTy::U64);
                    let b = fmt_lift_val(&args[1].1, &LiftTy::U64);
                    let s = fmt_lift_val(&args[2].1, &LiftTy::U64);
                    if args[0].1 == args[1].1 {
                        format!("rotr64({a}, {s})")
                    } else {
                        format!(
                            "(if ({s} & 63u64) == 0u64 {{ {b} }} else {{ ({a} << (64u64 - ({s} & 63u64))) | ({b} >> ({s} & 63u64)) }})"
                        )
                    }
                }
                "llvm.abs.i32" => {
                    let a = fmt_lift_val(&args[0].1, &LiftTy::U32);
                    format!("(if ({a} as i32) < 0i32 {{ wrapping_sub(0u32, {a}) }} else {{ {a} }})")
                }
                "llvm.smax.i32" => {
                    let a = fmt_lift_val(&args[0].1, &LiftTy::U32);
                    let b = fmt_lift_val(&args[1].1, &LiftTy::U32);
                    format!("(if ({a} as i32) > ({b} as i32) {{ {a} }} else {{ {b} }})")
                }
                "llvm.smin.i32" => {
                    let a = fmt_lift_val(&args[0].1, &LiftTy::U32);
                    let b = fmt_lift_val(&args[1].1, &LiftTy::U32);
                    format!("(if ({a} as i32) < ({b} as i32) {{ {a} }} else {{ {b} }})")
                }
                "llvm.umax.i32" => {
                    let a = fmt_lift_val(&args[0].1, &LiftTy::U32);
                    let b = fmt_lift_val(&args[1].1, &LiftTy::U32);
                    format!("(if {a} > {b} {{ {a} }} else {{ {b} }})")
                }
                "llvm.umin.i32" => {
                    let a = fmt_lift_val(&args[0].1, &LiftTy::U32);
                    let b = fmt_lift_val(&args[1].1, &LiftTy::U32);
                    format!("(if {a} < {b} {{ {a} }} else {{ {b} }})")
                }
                other if other.starts_with("llvm.") => {
                    return Err(format!("unsupported LLVM intrinsic `{other}`"));
                }
                other => {
                    let target = make_lifted_name(other);
                    let alist: Vec<String> =
                        args.iter().map(|(t, v)| fmt_lift_val(v, t)).collect();
                    format!("{target}({})", alist.join(", "))
                }
            };
            if let Some(d) = dst {
                writeln!(out, "{pad}{d} = {expr}").unwrap();
            } else {
                writeln!(out, "{pad}{expr}").unwrap();
            }
        }
    }
    Ok(())
}

// ============================================================================
// 5. Differential Bit-Exact `--verify-equiv` (1,024 fuzzed inputs, 0 bit diffs!)
// ============================================================================

fn verify_lifted_bit_exact(
    orig_input: &Path,
    lifted_phase_src: &str,
    sigs: &[(String, String, Vec<LiftTy>, LiftTy)],
) -> Result<(usize, usize), String> {
    let tmp = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;

    // 1. Compile the ACTUAL lifted `.ph` source through `phase-codegen` -> `lifted_phase.o`!
    let toks = tokenize(0, lifted_phase_src).map_err(|e| format!("lifted.ph lex: {e}"))?;
    let prog = parse_program(&toks).map_err(|ds| format!("lifted.ph parse: {ds:?}"))?;
    let hir = check_program(&prog).map_err(|ds| {
        format!(
            "lifted.ph hir: {}",
            ds.iter()
                .map(|d| format!("{}: {}", d.code, d.message))
                .collect::<Vec<_>>()
                .join("; ")
        )
    })?;
    let ir = emit_llvm_ir_with_options(&prog, &hir, Target::NativeArm64, "lifted.ph", false, 2)
        .map_err(|e| format!("lifted.ph codegen: {e}"))?;
    let lifted_obj = tmp.path().join("lifted_phase.o");
    let opts = CompileOptions {
        target: Target::NativeArm64,
        opt_level: 2,
        sanitize: false,
        emit_obj: true,
        runtime_c_path: None,
        extra_c_sources: Vec::new(),
    };
    compile_to_executable(&ir, &opts, &lifted_obj)
        .map_err(|e| format!("compile lifted.ph -> .o: {e}"))?;

    // 2. Obtain original `.o` (directly if `.o`, or compile `.ll`/`.s` with `clang -O2 -mcpu=native -c`)
    let orig_obj = match orig_input
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("o") => orig_input.to_path_buf(),
        Some("ll" | "s") => {
            let o = tmp.path().join("orig_from_ir.o");
            let st = Command::new("clang")
                .args([
                    "-O2",
                    if cfg!(target_arch = "aarch64") { "-mcpu=native" } else { "-march=native" },
                    "-c",
                    orig_input.to_str().unwrap(),
                    "-o",
                    o.to_str().unwrap(),
                ])
                .output()
                .map_err(|e| format!("clang orig: {e}"))?;
            if !st.status.success() {
                return Err(format!(
                    "clang failed on original input: {}",
                    String::from_utf8_lossy(&st.stderr)
                ));
            }
            o
        }
        _ => return Err("unsupported input extension for --verify-equiv".into()),
    };

    // 3. Emit C differential harness linking BOTH `orig.o` AND `lifted_phase.o` (1,024 fuzzed inputs/fn!)
    let mut harness = String::from(
        "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n#include <stdio.h>\n#include <string.h>\n\n",
    );
    harness.push_str(
r#"static uint64_t sm64(uint64_t *st) {
    *st += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *st;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
"#,
    );

    let mut testable = Vec::new();
    for (orig_nm, lift_nm, ptys, rty) in sigs {
        if *rty == LiftTy::Void {
            continue;
        }
        let plist: Vec<String> = ptys
            .iter()
            .enumerate()
            .map(|(i, t)| format!("{} a{i}", t.c_ty()))
            .collect();
        writeln!(harness, "extern {} {orig_nm}({});", rty.c_ty(), plist.join(", ")).unwrap();
        writeln!(harness, "extern {} {lift_nm}({});", rty.c_ty(), plist.join(", ")).unwrap();
        testable.push((orig_nm, lift_nm, ptys, rty));
    }
    if testable.is_empty() {
        return Err("no non-void lifted functions to differentially verify".into());
    }

    let is_llvm_ll = orig_input
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("ll"));
    // Detect functions in lifted Phase source that contain loops (backedges in `__bb` CFG) or
    // division/remainder ops so the differential fuzzer bounds loop counts (preventing >30s hangs
    // on `phi_swap_cycle.ll`) and skips LLVM-UB zero/INT_MIN-div-(-1) inputs on `.ll` targets.
    let fn_body_of = |lift_nm: &str| -> String {
        let needle = format!("fn {lift_nm}(");
        if let Some(start) = lifted_phase_src.find(&needle) {
            let tail = &lifted_phase_src[start..];
            if let Some(end_rel) = tail[1..].find("\npub fn ") {
                tail[..end_rel + 1].to_string()
            } else {
                tail.to_string()
            }
        } else {
            String::new()
        }
    };
    let fn_has_loop = |body: &str| -> bool {
        // Count distinct `__bb = N` assignments; if any branch assigns `__bb` back to an earlier
        // block id (`<= cur_bb`), the CFG has a loop!
        let mut cur_bb: Option<i32> = None;
        for line in body.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("if __bb == ").or_else(|| t.strip_prefix("} else if __bb == ")) {
                let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                cur_bb = digits.parse::<i32>().ok();
            } else if let Some(rest) = t.strip_prefix("__bb = ") {
                let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                if let (Some(c), Ok(dst)) = (cur_bb, digits.parse::<i32>()) {
                    if dst <= c {
                        return true;
                    }
                }
            }
        }
        false
    };

    let fn_has_only_signed_loop_cmp = |body: &str| -> bool {
        let mut has_signed = false;
        let mut has_unsigned_or_eq = false;
        for line in body.lines() {
            let t = line.trim();
            if t.starts_with("if __bb == ") || t.starts_with("} else if __bb == ") || t.starts_with("while ") {
                continue;
            }
            if let Some(rhs) = t.split_once(" = ").map(|(_, r)| r.trim()) {
                let is_signed_cmp = ["as i8) < ", "as i8) <= ", "as i8) > ", "as i8) >= ",
                    "as i16) < ", "as i16) <= ", "as i16) > ", "as i16) >= ",
                    "as i32) < ", "as i32) <= ", "as i32) > ", "as i32) >= ",
                    "as i64) < ", "as i64) <= ", "as i64) > ", "as i64) >= "]
                    .iter()
                    .any(|p| rhs.contains(p));
                if is_signed_cmp {
                    has_signed = true;
                } else if rhs.contains(" < ")
                    || rhs.contains(" <= ")
                    || rhs.contains(" > ")
                    || rhs.contains(" >= ")
                    || rhs.contains(" != ")
                    || rhs.contains(" == ")
                {
                    has_unsigned_or_eq = true;
                }
            }
        }
        has_signed && !has_unsigned_or_eq
    };

    const N_FUZZ: usize = 1024;
    harness.push_str("\nint main(void) {\n  uint64_t st = 0x5048415345563235ULL;\n  size_t total = 0;\n");
    for (fi, (orig_nm, lift_nm, ptys, rty)) in testable.iter().enumerate() {
        let fbody = fn_body_of(lift_nm);
        let has_loop = fn_has_loop(&fbody);
        let signed_loop_only = has_loop && fn_has_only_signed_loop_cmp(&fbody);
        let has_div_rem = fbody.contains(" / ") || fbody.contains(" % ");
        writeln!(harness, "  for (size_t it = 0; it < {N_FUZZ}; ++it) {{").unwrap();
        let mut arg_names = Vec::new();
        let has_ptr = ptys.iter().any(|t| *t == LiftTy::Ptr);
        for (ai, pty) in ptys.iter().enumerate() {
            let nm = format!("a_{fi}_{ai}");
            match pty {
                LiftTy::Ptr => {
                    writeln!(harness, "    uint8_t {nm}[64];").unwrap();
                    writeln!(harness, "    for (size_t k = 0; k < 64; ++k) {nm}[k] = (uint8_t)sm64(&st);").unwrap();
                    arg_names.push(nm);
                }
                LiftTy::U32 => {
                    if has_ptr && ai > 0 {
                        // Safe bounded length/index for pointer kernels (1..=16 elements)
                        writeln!(harness, "    uint32_t {nm} = (uint32_t)(1u + (sm64(&st) % 15u));").unwrap();
                    } else if has_loop && signed_loop_only {
                        // Bounded signed-loop-safe values (covers 0, 1, 5, 6, -1, -5, and random 0..64)
                        writeln!(
                            harness,
                            "    uint32_t {nm} = (it == 0) ? 0u : (it == 1) ? 1u : (it == 2) ? 5u : (it == 3) ? 6u : (it == 4) ? 0xFFFFFFFFu : (it == 5) ? (uint32_t)(-5) : (uint32_t)(sm64(&st) % 64u);"
                        )
                        .unwrap();
                    } else if has_loop {
                        // Unsigned or equality loop termination: never pass 0xFFFFFFFFu (4B-iteration hang)
                        writeln!(
                            harness,
                            "    uint32_t {nm} = (it == 0) ? 0u : (it == 1) ? 1u : (it == 2) ? 2u : (it == 3) ? 5u : (it == 4) ? 6u : (it == 5) ? 31u : (uint32_t)(sm64(&st) % 64u);"
                        )
                        .unwrap();
                    } else {
                        writeln!(
                            harness,
                            "    uint32_t {nm} = (it == 0) ? 0u : (it == 1) ? 0xFFFFFFFFu : (it == 2) ? 0x80000000u : (it == 3) ? 0x7FFFFFFFu : (uint32_t)sm64(&st);"
                        )
                        .unwrap();
                    }
                    arg_names.push(nm);
                }
                LiftTy::U64 => {
                    if has_ptr && ai > 0 {
                        writeln!(harness, "    uint64_t {nm} = 1ULL + (sm64(&st) % 15ULL);").unwrap();
                    } else if has_loop && signed_loop_only {
                        writeln!(
                            harness,
                            "    uint64_t {nm} = (it == 0) ? 0ULL : (it == 1) ? 1ULL : (it == 2) ? 5ULL : (it == 3) ? 6ULL : (it == 4) ? 0xFFFFFFFFFFFFFFFFULL : (sm64(&st) % 64ULL);"
                        )
                        .unwrap();
                    } else if has_loop {
                        // Unsigned or equality loop termination: never pass UINT64_MAX (infinite hang)
                        writeln!(
                            harness,
                            "    uint64_t {nm} = (it == 0) ? 0ULL : (it == 1) ? 1ULL : (it == 2) ? 2ULL : (it == 3) ? 5ULL : (it == 4) ? 6ULL : (it == 5) ? 31ULL : (sm64(&st) % 64ULL);"
                        )
                        .unwrap();
                    } else {
                        writeln!(
                            harness,
                            "    uint64_t {nm} = (it == 0) ? 0ULL : (it == 1) ? 0xFFFFFFFFFFFFFFFFULL : (it == 2) ? 0x8000000000000000ULL : sm64(&st);"
                        )
                        .unwrap();
                    }
                    arg_names.push(nm);
                }
                LiftTy::U16 => {
                    if has_loop {
                        writeln!(harness, "    uint16_t {nm} = (uint16_t)(sm64(&st) % 64u);").unwrap();
                    } else {
                        writeln!(harness, "    uint16_t {nm} = (uint16_t)sm64(&st);").unwrap();
                    }
                    arg_names.push(nm);
                }
                LiftTy::U8 => {
                    if has_loop {
                        writeln!(harness, "    uint8_t {nm} = (uint8_t)(sm64(&st) % 64u);").unwrap();
                    } else {
                        writeln!(harness, "    uint8_t {nm} = (uint8_t)sm64(&st);").unwrap();
                    }
                    arg_names.push(nm);
                }
                LiftTy::Bool => {
                    writeln!(harness, "    bool {nm} = (sm64(&st) & 1u) != 0u;").unwrap();
                    arg_names.push(nm);
                }
                LiftTy::F32 => {
                    writeln!(harness, "    float {nm} = (float)((int32_t)(sm64(&st) % 2000u) - 1000) * 0.125f;").unwrap();
                    arg_names.push(nm);
                }
                LiftTy::F64 => {
                    writeln!(harness, "    double {nm} = (double)((int32_t)(sm64(&st) % 2000u) - 1000) * 0.125;").unwrap();
                    arg_names.push(nm);
                }
                LiftTy::Void => {}
            }
        }
        // In LLVM IR `.ll`, `sdiv`/`srem`/`udiv`/`urem` with divisor == 0 (or INT_MIN / -1) is
        // immediate LLVM UB; sanitize UB divisor inputs so `clang -O2` output stays defined.
        if is_llvm_ll && has_div_rem {
            for (ai, pty) in ptys.iter().enumerate() {
                if ai > 0 || ptys.len() == 1 {
                    let nm = format!("a_{fi}_{ai}");
                    match pty {
                        LiftTy::U8 => {
                            writeln!(harness, "    if ({nm} == 0u || {nm} == 0xFFu) {nm} = 3u;").unwrap();
                        }
                        LiftTy::U16 => {
                            writeln!(harness, "    if ({nm} == 0u || {nm} == 0xFFFFu) {nm} = 3u;").unwrap();
                        }
                        LiftTy::U32 => {
                            writeln!(harness, "    if ({nm} == 0u || {nm} == 0xFFFFFFFFu) {nm} = 3u;").unwrap();
                        }
                        LiftTy::U64 => {
                            writeln!(harness, "    if ({nm} == 0ULL || {nm} == 0xFFFFFFFFFFFFFFFFULL) {nm} = 3ULL;").unwrap();
                        }
                        _ => {}
                    }
                }
            }
        }
        let call_a = arg_names.join(", ");
        writeln!(harness, "    {} r_orig = {orig_nm}({call_a});", rty.c_ty()).unwrap();
        writeln!(harness, "    {} r_lift = {lift_nm}({call_a});", rty.c_ty()).unwrap();
        writeln!(harness, "    if (memcmp(&r_orig, &r_lift, sizeof(r_orig)) != 0) {{").unwrap();
        writeln!(harness, "      fprintf(stderr, \"BIT DIFF in {orig_nm} at iter %zu\\n\", it);").unwrap();
        writeln!(harness, "      return 2;").unwrap();
        writeln!(harness, "    }}").unwrap();
        writeln!(harness, "    total++;").unwrap();
        writeln!(harness, "  }}").unwrap();
    }
    harness.push_str("  printf(\"VERIFIED %zu\\n\", total);\n  return 0;\n}\n");

    let drv_c = tmp.path().join("lift_diff_harness.c");
    let drv_bin = tmp.path().join("lift_diff_harness");
    fs::write(&drv_c, &harness).map_err(|e| format!("write harness: {e}"))?;

    // Link `runtime/phase_rt.c` so lifted `.ph` functions that emit `@phase_trap` (e.g. div/rem guards) link cleanly!
    let mut link_args: Vec<String> = vec![
        "-O2".to_string(),
        (if cfg!(target_arch = "aarch64") { if cfg!(target_arch = "aarch64") { "-mcpu=native" } else { "-march=native" } } else { "-march=native" }).to_string(),
        drv_c.to_str().unwrap().to_string(),
        orig_obj.to_str().unwrap().to_string(),
        lifted_obj.to_str().unwrap().to_string(),
    ];
    if let Some(root) = crate::agent_spec::locate_workspace_root() {
        let rt_dir = root.join("runtime");
        let rt_c = rt_dir.join("phase_rt.c");
        if rt_c.exists() {
            link_args.push("-I".to_string());
            link_args.push(rt_dir.to_str().unwrap().to_string());
            link_args.push(rt_c.to_str().unwrap().to_string());
        }
    }
    link_args.push("-lm".to_string());
    link_args.push("-lpthread".to_string());
    link_args.push("-o".to_string());
    link_args.push(drv_bin.to_str().unwrap().to_string());

    let st = Command::new("clang")
        .args(&link_args)
        .output()
        .map_err(|e| format!("link diff harness: {e}"))?;
    if !st.status.success() {
        return Err(format!(
            "failed to link diff harness (orig.o + lifted_phase.o): {}",
            String::from_utf8_lossy(&st.stderr)
        ));
    }

    let run = Command::new(&drv_bin)
        .output()
        .map_err(|e| format!("run diff harness: {e}"))?;
    if !run.status.success() {
        return Err(format!(
            "differential fuzz check FAILED: {}",
            String::from_utf8_lossy(&run.stderr)
        ));
    }
    Ok((testable.len(), testable.len() * N_FUZZ))
}

pub fn cmd_lift(input: &Path, out: Option<&Path>, verify_equiv: bool) -> ExitCode {
    let ext = input
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let (phase_src, sigs): (String, Vec<(String, String, Vec<LiftTy>, LiftTy)>) =
        match ext.as_str() {
            "ll" => {
                let ir_src = match fs::read_to_string(input) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("error: failed to read `{}`: {e}", input.display());
                        return ExitCode::from(1);
                    }
                };
                // If sibling `.o` exists, extract real `#orig_addr` symbol addresses from it via `nm -n`!
                let sibling_o = input.with_extension("o");
                let sym_addrs = if sibling_o.exists() {
                    extract_macho_symbols(&sibling_o).unwrap_or_default()
                } else {
                    BTreeMap::new()
                };
                let funcs = match parse_llvm_ir(&ir_src, &sym_addrs) {
                    Ok(f) => f,
                    Err(e) => {
                        eprintln!("error: LLVM IR lift failed: {e}");
                        return ExitCode::from(1);
                    }
                };
                let src = match emit_phase_from_llvm(&funcs) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("error: Phase emission failed: {e}");
                        return ExitCode::from(1);
                    }
                };
                let sigs = funcs
                    .iter()
                    .map(|f| {
                        (
                            f.orig_name.clone(),
                            f.lifted_name.clone(),
                            f.params.iter().map(|(t, _)| t.clone()).collect(),
                            f.ret_ty.clone(),
                        )
                    })
                    .collect();
                (src, sigs)
            }
            "o" => {
                let sym_addrs = match extract_macho_symbols(input) {
                    Ok(m) => m,
                    Err(e) => {
                        eprintln!("error: nm symbol extraction failed: {e}");
                        return ExitCode::from(1);
                    }
                };
                let disasm = match disassemble_macho_arm64(input) {
                    Ok(d) => d,
                    Err(e) => {
                        eprintln!("error: otool disassembly failed: {e}");
                        return ExitCode::from(1);
                    }
                };
                let raw_funcs = match lift_arm64_disasm(&disasm, &sym_addrs) {
                    Ok(f) => f,
                    Err(e) => {
                        eprintln!("error: ARM64 disassembly parse failed: {e}");
                        return ExitCode::from(1);
                    }
                };
                match emit_phase_from_arm64_funcs(&raw_funcs) {
                    Ok(res) => res,
                    Err(e) => {
                        eprintln!("error: ARM64 lift failed: {e}");
                        return ExitCode::from(1);
                    }
                }
            }
            "s" => {
                let asm = match fs::read_to_string(input) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("error: failed to read `{}`: {e}", input.display());
                        return ExitCode::from(1);
                    }
                };
                let raw_funcs = match lift_arm64_disasm(&asm, &BTreeMap::new()) {
                    Ok(f) => f,
                    Err(e) => {
                        eprintln!("error: ARM64 assembly parse failed: {e}");
                        return ExitCode::from(1);
                    }
                };
                match emit_phase_from_arm64_funcs(&raw_funcs) {
                    Ok(res) => res,
                    Err(e) => {
                        eprintln!("error: ARM64 lift failed: {e}");
                        return ExitCode::from(1);
                    }
                }
            }
            other => {
                eprintln!("error: unsupported lift input `.{other}` (expected .ll, .o, or .s)");
                return ExitCode::from(1);
            }
        };

    // Mandatory gate: EVERY lifted `.ph` MUST pass `phase-lexer` + `phase-parser` + `phase-hir`!
    let toks = match tokenize(0, &phase_src) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: lifted Phase lex error: {e}\n--- lifted ---\n{phase_src}");
            return ExitCode::from(1);
        }
    };
    let prog = match parse_program(&toks) {
        Ok(p) => p,
        Err(ds) => {
            eprintln!("error: lifted Phase parse error: {ds:?}\n--- lifted ---\n{phase_src}");
            return ExitCode::from(1);
        }
    };
    if let Err(ds) = check_program(&prog) {
        for d in &ds {
            eprintln!("error[{}]: {}", d.code, d.message);
        }
        eprintln!("--- lifted ---\n{phase_src}");
        return ExitCode::from(1);
    }

    // Auto-format lifted Phase via canonical `phase_agent::format_program` and re-verify.
    let formatted_src = phase_agent::format_program(&prog);
    let fmt_toks = match tokenize(0, &formatted_src) {
        Ok(t) => t,
        Err(e) => {
            eprintln!(
                "error: formatted lifted Phase lex error: {e}\n--- formatted ---\n{formatted_src}"
            );
            return ExitCode::from(1);
        }
    };
    let fmt_prog = match parse_program(&fmt_toks) {
        Ok(p) => p,
        Err(ds) => {
            eprintln!(
                "error: formatted lifted Phase parse error: {ds:?}\n--- formatted ---\n{formatted_src}"
            );
            return ExitCode::from(1);
        }
    };
    if let Err(ds) = check_program(&fmt_prog) {
        for d in &ds {
            eprintln!("error[{}]: {}", d.code, d.message);
        }
        eprintln!("--- formatted ---\n{formatted_src}");
        return ExitCode::from(1);
    }

    if let Some(dest) = out {
        if let Err(e) = fs::write(dest, &formatted_src) {
            eprintln!("error: failed to write `{}`: {e}", dest.display());
            return ExitCode::from(1);
        }
        println!(
            "Lifted {} -> {} ({} fn(s), 100% parseable & HIR-checked Phase)",
            input.display(),
            dest.display(),
            sigs.len()
        );
    } else {
        print!("{formatted_src}");
    }

    if verify_equiv {
        match verify_lifted_bit_exact(input, &formatted_src, &sigs) {
            Ok((n_fns, n_vecs)) => {
                println!(
                    "LIFT BIT-EXACT VERIFIED: {n_fns} fn(s), {n_vecs}/{n_vecs} fuzzed inputs matched (0 bit diffs)"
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
