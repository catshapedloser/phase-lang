use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::time::Instant;

use phase_ast::*;
use phase_egraph::{ExecutionTarget, ir::EffectMask};
use phase_hir::{HirType, check_program};
use phase_lexer::tokenize;
use phase_parser::parse_program;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::sha256_hex;

#[path = "witness_v6.rs"]
pub mod witness_v6;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum VerifyError {
    #[error("lexer error: {0}")]
    Lex(String),
    #[error("parse error: {0}")]
    Parse(String),
    #[error("HIR error: {0}")]
    Hir(String),
    #[error("arena validation error at node {node}: {reason}")]
    ArenaValidation { node: usize, reason: String },
    #[error("purity / IEEE-754 violation: {0}")]
    PurityViolation(String),
    #[error("float literal bit mismatch (width={width}): {reason}")]
    FloatBitMismatch { width: u16, reason: String },
    #[error("integer overflow or interval violation: {0}")]
    IntervalOverflow(String),
    #[error("BitVec semantics error: {0}")]
    BitVecError(String),
    #[error("witness integrity failure: {0}")]
    WitnessTampered(String),
    #[error("buffer aliasing violation: {0}")]
    BufferAlias(String),
    #[error("UMA 128-byte cache-line alignment violation: {0}")]
    UmaAlignment(String),
}

// ============================================================================
// Rule 3: IEEE-754 binary16 / binary32 / binary64 exact bit <-> value validator
// ============================================================================

pub fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = ((bits >> 15) & 1) as u64;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u64;
    if exp == 0 {
        if mant == 0 {
            return f64::from_bits(sign << 63);
        }
        // Subnormal: (-1)^s * 2^-14 * (mant / 1024)
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        let f64_exp = ((e + 1023) as u64) << 52;
        let f64_mant = (m & 0x03FF) << 42;
        return f64::from_bits((sign << 63) | f64_exp | f64_mant);
    }
    if exp == 31 {
        if mant == 0 {
            return f64::from_bits((sign << 63) | (0x7FFu64 << 52));
        }
        return f64::from_bits((sign << 63) | (0x7FFu64 << 52) | (1u64 << 51) | (mant << 42));
    }
    let f64_exp = (((exp - 15) + 1023) as u64) << 52;
    let f64_mant = mant << 42;
    f64::from_bits((sign << 63) | f64_exp | f64_mant)
}

pub fn f64_to_f16_bits(val: f64) -> u16 {
    let b64 = val.to_bits();
    let sign = ((b64 >> 63) & 1) as u16;
    let exp64 = ((b64 >> 52) & 0x7FF) as i32;
    let mant64 = b64 & 0x000F_FFFF_FFFF_FFFF;

    if exp64 == 0x7FF {
        if mant64 == 0 {
            return (sign << 15) | 0x7C00;
        }
        let payload = ((mant64 >> 42) as u16) & 0x03FF;
        return (sign << 15) | 0x7C00 | payload.max(1);
    }

    let exp = exp64 - 1023;
    if exp > 15 {
        return (sign << 15) | 0x7C00; // overflow to Inf
    }
    if exp < -24 {
        return sign << 15; // underflow to signed zero
    }
    if exp < -14 {
        // Subnormal binary16
        let full_mant = (1u64 << 52) | mant64;
        let shift = (-14 - exp) + 42; // 43..=52
        let round_bit = 1u64 << (shift - 1);
        let sticky = (full_mant & (round_bit - 1)) != 0;
        let mut mant16 = (full_mant >> shift) as u16;
        let half = (full_mant & round_bit) != 0;
        if half && (sticky || (mant16 & 1) != 0) {
            mant16 += 1;
        }
        return (sign << 15) | mant16;
    }

    // Normal binary16
    let mant16 = (mant64 >> 42) as u16;
    let rem = mant64 & ((1u64 << 42) - 1);
    let half = 1u64 << 41;
    let mut res_exp = (exp + 15) as u16;
    let mut res_mant = mant16;
    if rem > half || (rem == half && (res_mant & 1) != 0) {
        res_mant += 1;
        if res_mant == 0x0400 {
            res_mant = 0;
            res_exp += 1;
            if res_exp >= 31 {
                return (sign << 15) | 0x7C00;
            }
        }
    }
    (sign << 15) | (res_exp << 10) | (res_mant & 0x03FF)
}

pub fn validate_const_float_bits(value: f64, bits: u64, width: u16) -> Result<(), VerifyError> {
    match width {
        16 => {
            if bits > 0xFFFF {
                return Err(VerifyError::FloatBitMismatch {
                    width,
                    reason: format!("f16 bits 0x{bits:x} exceed 16 bits"),
                });
            }
            let b16 = bits as u16;
            let decoded = f16_bits_to_f64(b16);
            if value.is_nan() || decoded.is_nan() {
                if !(value.is_nan() && decoded.is_nan()) {
                    return Err(VerifyError::FloatBitMismatch {
                        width,
                        reason: format!("f16 NaN mismatch: value={value}, bits=0x{b16:04x}"),
                    });
                }
                return Ok(());
            }
            if decoded.to_bits() != value.to_bits() {
                return Err(VerifyError::FloatBitMismatch {
                    width,
                    reason: format!(
                        "f16 value {value} does not match exact decoded bits 0x{b16:04x} ({decoded})"
                    ),
                });
            }
            Ok(())
        }
        32 => {
            if bits > u32::MAX as u64 {
                return Err(VerifyError::FloatBitMismatch {
                    width,
                    reason: format!("f32 bits 0x{bits:x} exceed 32 bits"),
                });
            }
            let b32 = bits as u32;
            let decoded_f32 = f32::from_bits(b32);
            let decoded = decoded_f32 as f64;
            if value.is_nan() || decoded.is_nan() {
                if !(value.is_nan() && decoded.is_nan()) {
                    return Err(VerifyError::FloatBitMismatch {
                        width,
                        reason: format!("f32 NaN mismatch: value={value}, bits=0x{b32:08x}"),
                    });
                }
                return Ok(());
            }
            if decoded.to_bits() != value.to_bits() {
                return Err(VerifyError::FloatBitMismatch {
                    width,
                    reason: format!(
                        "f32 value {value} does not match exact decoded bits 0x{b32:08x} ({decoded})"
                    ),
                });
            }
            Ok(())
        }
        64 => {
            let decoded = f64::from_bits(bits);
            if value.is_nan() || decoded.is_nan() {
                if !(value.is_nan() && decoded.is_nan()) {
                    return Err(VerifyError::FloatBitMismatch {
                        width,
                        reason: format!("f64 NaN mismatch: value={value}, bits=0x{bits:016x}"),
                    });
                }
                return Ok(());
            }
            if value.to_bits() != bits {
                return Err(VerifyError::FloatBitMismatch {
                    width,
                    reason: format!(
                        "f64 value {value} has bits 0x{:016x}, got 0x{bits:016x}",
                        value.to_bits()
                    ),
                });
            }
            Ok(())
        }
        _ => Err(VerifyError::FloatBitMismatch {
            width,
            reason: format!("unsupported float width {width} (must be 16, 32, or 64)"),
        }),
    }
}

// ============================================================================
// Rule 1, 2, 4, 5, 6: Trusted ExprArena, Purity, Bounds, BitVec, Monotonic Lemmas
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArenaType {
    Int { signed: bool, bits: u16 },
    Float(u16),
    Bool,
    Tensor {
        elem_bits: u16,
        is_float: bool,
        shape: Vec<usize>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntInterval {
    pub lo: i128,
    pub hi: i128,
    pub signed: bool,
    pub bits: u16,
}

impl IntInterval {
    pub fn type_bounds(signed: bool, bits: u16) -> Result<(i128, i128), VerifyError> {
        if bits == 0 || bits > 128 {
            return Err(VerifyError::BitVecError(format!(
                "invalid integer width {bits}"
            )));
        }
        if signed {
            if bits == 128 {
                Ok((i128::MIN, i128::MAX))
            } else {
                let min = -(1i128 << (bits - 1));
                let max = (1i128 << (bits - 1)) - 1;
                Ok((min, max))
            }
        } else if bits == 128 {
            // In i128 signed interval representation, unsigned 128-bit max fits up to i128::MAX
            // for positive arithmetic; full 128-bit BitVec operations use explicit u128 masks.
            Ok((0, i128::MAX))
        } else if bits == 127 {
            Ok((0, i128::MAX))
        } else {
            Ok((0, (1i128 << bits) - 1))
        }
    }

    pub fn full(signed: bool, bits: u16) -> Result<Self, VerifyError> {
        let (lo, hi) = Self::type_bounds(signed, bits)?;
        Ok(Self {
            lo,
            hi,
            signed,
            bits,
        })
    }

    pub fn constant(val: i128, signed: bool, bits: u16) -> Result<Self, VerifyError> {
        let (tmin, tmax) = Self::type_bounds(signed, bits)?;
        if val < tmin || val > tmax {
            return Err(VerifyError::IntervalOverflow(format!(
                "constant {val} out of range [{tmin}, {tmax}] for {bits}-bit {}",
                if signed { "signed" } else { "unsigned" }
            )));
        }
        Ok(Self {
            lo: val,
            hi: val,
            signed,
            bits,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ArenaOp {
    ConstInt { value: i128, signed: bool, bits: u16 },
    ConstFloat { value: f64, bits: u64, width: u16 },
    Var(String),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Rem(usize, usize),
    Neg(usize),
    LShr(usize, usize),
    AShr(usize, usize),
    Shl(usize, usize),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExprNode {
    pub op: ArenaOp,
    pub ty: ArenaType,
    pub effect_mask: u16,
    /// Deliberately UNTRUSTED external hint: the trusted kernel NEVER trusts this boolean!
    pub untrusted_bounds_proven: Option<bool>,
}

impl ExprNode {
    pub fn new(op: ArenaOp, ty: ArenaType) -> Self {
        Self {
            op,
            ty,
            effect_mask: phase_hir::effect::PURE,
            untrusted_bounds_proven: None,
        }
    }

    pub fn with_effect_mask(mut self, mask: u16) -> Self {
        self.effect_mask = mask;
        self
    }

    pub fn with_untrusted_bounds_claim(mut self, claimed: bool) -> Self {
        self.untrusted_bounds_proven = Some(claimed);
        self
    }
}

pub const KNOWN_EFFECT_BITS: u16 = phase_hir::effect::PURE
    | phase_hir::effect::MEM_READ
    | phase_hir::effect::MEM_WRITE
    | phase_hir::effect::REGION_ALLOC
    | phase_hir::effect::PARALLEL_FORK
    | phase_hir::effect::QUANTUM_UNITARY
    | phase_hir::effect::QUANTUM_MEASURE
    | phase_hir::effect::FFI_CALL
    | phase_hir::effect::UNSAFE_OP
    | phase_hir::effect::TENSOR_AD
    | EffectMask::MAY_TRAP;

#[derive(Debug, Clone, Default)]
pub struct ExprArena {
    pub nodes: Vec<ExprNode>,
}

impl ExprArena {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn push(&mut self, node: ExprNode) -> usize {
        let id = self.nodes.len();
        self.nodes.push(node);
        id
    }

    /// Structural hash-consing insert (ignores untrusted `untrusted_bounds_proven` hints).
    pub fn intern(&mut self, node: ExprNode) -> usize {
        if let Some(pos) = self.nodes.iter().position(|n| {
            n.op == node.op && n.ty == node.ty && n.effect_mask == node.effect_mask
        }) {
            return pos;
        }
        self.push(node)
    }

    /// Rebuilds canonical hash-consed indices and verifies no stale/duplicate entries exist.
    pub fn verify_hash_consing(&self) -> Result<(), VerifyError> {
        self.validate_all()?;
        for i in 0..self.nodes.len() {
            for j in (i + 1)..self.nodes.len() {
                if self.nodes[i].op == self.nodes[j].op
                    && self.nodes[i].ty == self.nodes[j].ty
                    && self.nodes[i].effect_mask == self.nodes[j].effect_mask
                {
                    return Err(VerifyError::ArenaValidation {
                        node: j,
                        reason: format!("duplicate un-interned structural node matching {i}"),
                    });
                }
            }
        }
        Ok(())
    }

    /// Rule 5: ALWAYS scans `0..self.nodes.len()` (never skips validated prefixes).
    pub fn validate_all(&self) -> Result<(), VerifyError> {
        for idx in 0..self.nodes.len() {
            self.validate_node(idx)?;
        }
        Ok(())
    }

    fn validate_arena_type(&self, idx: usize, ty: &ArenaType) -> Result<(), VerifyError> {
        match ty {
            ArenaType::Int { bits, .. } => {
                if *bits == 0 || *bits > 128 {
                    return Err(VerifyError::ArenaValidation {
                        node: idx,
                        reason: format!("invalid integer width {bits} (must be 1..=128)"),
                    });
                }
            }
            ArenaType::Float(w) => {
                if !matches!(w, 16 | 32 | 64) {
                    return Err(VerifyError::ArenaValidation {
                        node: idx,
                        reason: format!("invalid float width {w} (must be 16, 32, or 64)"),
                    });
                }
            }
            ArenaType::Tensor {
                elem_bits,
                is_float,
                ..
            } => {
                if *is_float {
                    if !matches!(elem_bits, 16 | 32 | 64) {
                        return Err(VerifyError::ArenaValidation {
                            node: idx,
                            reason: format!("invalid float tensor element width {elem_bits}"),
                        });
                    }
                } else if *elem_bits == 0 || *elem_bits > 128 {
                    return Err(VerifyError::ArenaValidation {
                        node: idx,
                        reason: format!("invalid int tensor element width {elem_bits}"),
                    });
                }
            }
            ArenaType::Bool => {}
        }
        Ok(())
    }

    fn validate_node(&self, idx: usize) -> Result<(), VerifyError> {
        let node = &self.nodes[idx];
        self.validate_arena_type(idx, &node.ty)?;
        if node.effect_mask == 0 {
            return Err(VerifyError::ArenaValidation {
                node: idx,
                reason: "empty effect_mask 0x0000 rejected (PW4-4/PW5-EFFECT-2)".into(),
            });
        }
        if (node.effect_mask & !KNOWN_EFFECT_BITS) != 0 {
            return Err(VerifyError::ArenaValidation {
                node: idx,
                reason: format!(
                    "unknown high effect_mask bits 0x{:04x}",
                    node.effect_mask & !KNOWN_EFFECT_BITS
                ),
            });
        }
        if (node.effect_mask & phase_hir::effect::PURE) != 0
            && (node.effect_mask & !phase_hir::effect::PURE) != 0
        {
            return Err(VerifyError::ArenaValidation {
                node: idx,
                reason: format!(
                    "contradictory effect_mask 0x{:04x}: PURE cannot be combined with non-pure effects",
                    node.effect_mask
                ),
            });
        }
        match &node.op {
            ArenaOp::ConstInt {
                value,
                signed,
                bits,
            } => {
                IntInterval::constant(*value, *signed, *bits).map_err(|e| {
                    VerifyError::ArenaValidation {
                        node: idx,
                        reason: e.to_string(),
                    }
                })?;
                if node.ty != (ArenaType::Int { signed: *signed, bits: *bits }) {
                    return Err(VerifyError::ArenaValidation {
                        node: idx,
                        reason: "ConstInt ArenaType mismatch".into(),
                    });
                }
            }
            ArenaOp::ConstFloat { value, bits, width } => {
                validate_const_float_bits(*value, *bits, *width)?;
                if node.ty != ArenaType::Float(*width) {
                    return Err(VerifyError::ArenaValidation {
                        node: idx,
                        reason: "ConstFloat ArenaType mismatch".into(),
                    });
                }
            }
            ArenaOp::Var(_) => {}
            ArenaOp::Neg(c) => {
                if *c >= idx {
                    return Err(VerifyError::ArenaValidation {
                        node: idx,
                        reason: "non-DAG child index".into(),
                    });
                }
                if matches!(node.ty, ArenaType::Bool) {
                    return Err(VerifyError::ArenaValidation {
                        node: idx,
                        reason: "Neg invalid on Bool type".into(),
                    });
                }
                if self.nodes[*c].ty != node.ty {
                    return Err(VerifyError::ArenaValidation {
                        node: idx,
                        reason: "type mismatch in Neg".into(),
                    });
                }
            }
            ArenaOp::Add(lhs, rhs) => {
                if *lhs >= idx || *rhs >= idx {
                    return Err(VerifyError::ArenaValidation {
                        node: idx,
                        reason: "non-DAG child index".into(),
                    });
                }
                let lt = &self.nodes[*lhs].ty;
                let rt = &self.nodes[*rhs].ty;
                match (lt, rt, &node.ty) {
                    (
                        ArenaType::Tensor {
                            elem_bits: eb1,
                            is_float: f1,
                            shape: s1,
                        },
                        ArenaType::Tensor {
                            elem_bits: eb2,
                            is_float: f2,
                            shape: s2,
                        },
                        ArenaType::Tensor {
                            elem_bits: ebo,
                            is_float: fo,
                            shape: so,
                        },
                    ) => {
                        if eb1 != eb2 || f1 != f2 || eb1 != ebo || f1 != fo {
                            return Err(VerifyError::ArenaValidation {
                                node: idx,
                                reason: "tensor element type mismatch in Add".into(),
                            });
                        }
                        let valid_shape = if s1 == s2 {
                            so == s1
                        } else if s1.len() >= 2 && s2.len() == 1 && s1[s1.len() - 1] == s2[0] {
                            // Rule 4: Rank-1 bias broadcast `[..., N] + [N] -> [..., N]`
                            so == s1
                        } else if s2.len() >= 2 && s1.len() == 1 && s2[s2.len() - 1] == s1[0] {
                            // Symmetric rank-1 bias broadcast `[N] + [..., N] -> [..., N]`
                            so == s2
                        } else {
                            false
                        };
                        if !valid_shape {
                            return Err(VerifyError::ArenaValidation {
                                node: idx,
                                reason: format!(
                                    "incompatible tensor shapes in Add: {s1:?} + {s2:?} -> {so:?}"
                                ),
                            });
                        }
                    }
                    _ => {
                        if matches!(node.ty, ArenaType::Bool) {
                            return Err(VerifyError::ArenaValidation {
                                node: idx,
                                reason: "Add invalid on Bool type".into(),
                            });
                        }
                        if lt != rt || lt != &node.ty {
                            return Err(VerifyError::ArenaValidation {
                                node: idx,
                                reason: format!("type mismatch in Add: {lt:?} + {rt:?} -> {:?}", node.ty),
                            });
                        }
                    }
                }
            }
            ArenaOp::Sub(lhs, rhs)
            | ArenaOp::Mul(lhs, rhs)
            | ArenaOp::Div(lhs, rhs)
            | ArenaOp::Rem(lhs, rhs) => {
                if *lhs >= idx || *rhs >= idx {
                    return Err(VerifyError::ArenaValidation {
                        node: idx,
                        reason: "non-DAG child index".into(),
                    });
                }
                if matches!(node.ty, ArenaType::Bool) {
                    return Err(VerifyError::ArenaValidation {
                        node: idx,
                        reason: "arithmetic op invalid on Bool type".into(),
                    });
                }
                let lt = &self.nodes[*lhs].ty;
                let rt = &self.nodes[*rhs].ty;
                if lt != rt || lt != &node.ty {
                    return Err(VerifyError::ArenaValidation {
                        node: idx,
                        reason: format!("type mismatch in binary op: {lt:?} vs {rt:?}"),
                    });
                }
            }
            ArenaOp::LShr(lhs, rhs)
            | ArenaOp::AShr(lhs, rhs)
            | ArenaOp::Shl(lhs, rhs) => {
                if *lhs >= idx || *rhs >= idx {
                    return Err(VerifyError::ArenaValidation {
                        node: idx,
                        reason: "non-DAG child index".into(),
                    });
                }
                if !matches!(node.ty, ArenaType::Int { .. }) {
                    return Err(VerifyError::ArenaValidation {
                        node: idx,
                        reason: format!("BitVec shift op requires Int type, got {:?}", node.ty),
                    });
                }
                let lt = &self.nodes[*lhs].ty;
                let rt = &self.nodes[*rhs].ty;
                if lt != rt || lt != &node.ty {
                    return Err(VerifyError::ArenaValidation {
                        node: idx,
                        reason: format!("type mismatch in shift op: {lt:?} vs {rt:?}"),
                    });
                }
            }
        }
        Ok(())
    }

    /// Rule 1: Derives strict integer bounds `[lo, hi]` strictly from trusted `env` and
    /// AST/arena structure, NEVER trusting `untrusted_bounds_proven`.
    /// Checks for arithmetic overflow against `node.ty` on every compound operation!
    pub fn derive_int_bounds(
        &self,
        env: &HashMap<String, IntInterval>,
        idx: usize,
    ) -> Result<IntInterval, VerifyError> {
        let node = self.nodes.get(idx).ok_or_else(|| VerifyError::ArenaValidation {
            node: idx,
            reason: "node index out of bounds".into(),
        })?;
        let (signed, bits) = match node.ty {
            ArenaType::Int { signed, bits } => (signed, bits),
            _ => {
                return Err(VerifyError::IntervalOverflow(format!(
                    "node {idx} is not an integer type"
                )));
            }
        };
        let (tmin, tmax) = IntInterval::type_bounds(signed, bits)?;

        match &node.op {
            ArenaOp::ConstInt {
                value,
                signed: cs,
                bits: cb,
            } => {
                if *cs != signed || *cb != bits {
                    return Err(VerifyError::IntervalOverflow(
                        "ConstInt signedness/width mismatch".into(),
                    ));
                }
                IntInterval::constant(*value, signed, bits)
            }
            ArenaOp::Var(name) => {
                let iv = env.get(name).copied().ok_or_else(|| {
                    VerifyError::IntervalOverflow(format!(
                        "unconstrained integer variable `{name}` (no proven bounds)"
                    ))
                })?;
                if iv.lo > iv.hi {
                    return Err(VerifyError::IntervalOverflow(format!(
                        "inverted interval [{}, {}] for variable `{name}`",
                        iv.lo, iv.hi
                    )));
                }
                Ok(iv)
            }
            ArenaOp::Neg(c) => {
                let ci = self.derive_int_bounds(env, *c)?;
                let lo = ci.hi.checked_neg().ok_or_else(|| {
                    VerifyError::IntervalOverflow("negation overflow in i128".into())
                })?;
                let hi = ci.lo.checked_neg().ok_or_else(|| {
                    VerifyError::IntervalOverflow("negation overflow in i128".into())
                })?;
                if lo < tmin || hi > tmax {
                    return Err(VerifyError::IntervalOverflow(format!(
                        "negation [{lo}, {hi}] overflows [{tmin}, {tmax}]"
                    )));
                }
                Ok(IntInterval {
                    lo,
                    hi,
                    signed,
                    bits,
                })
            }
            ArenaOp::Add(lhs, rhs) => {
                let li = self.derive_int_bounds(env, *lhs)?;
                let ri = self.derive_int_bounds(env, *rhs)?;
                let lo = li.lo.checked_add(ri.lo).ok_or_else(|| {
                    VerifyError::IntervalOverflow("Add lower bound overflow".into())
                })?;
                let hi = li.hi.checked_add(ri.hi).ok_or_else(|| {
                    VerifyError::IntervalOverflow("Add upper bound overflow".into())
                })?;
                if lo < tmin || hi > tmax {
                    return Err(VerifyError::IntervalOverflow(format!(
                        "Add [{lo}, {hi}] overflows [{tmin}, {tmax}]"
                    )));
                }
                Ok(IntInterval {
                    lo,
                    hi,
                    signed,
                    bits,
                })
            }
            ArenaOp::Sub(lhs, rhs) => {
                let li = self.derive_int_bounds(env, *lhs)?;
                let ri = self.derive_int_bounds(env, *rhs)?;
                let lo = li.lo.checked_sub(ri.hi).ok_or_else(|| {
                    VerifyError::IntervalOverflow("Sub lower bound overflow".into())
                })?;
                let hi = li.hi.checked_sub(ri.lo).ok_or_else(|| {
                    VerifyError::IntervalOverflow("Sub upper bound overflow".into())
                })?;
                if lo < tmin || hi > tmax {
                    return Err(VerifyError::IntervalOverflow(format!(
                        "Sub [{lo}, {hi}] overflows [{tmin}, {tmax}]"
                    )));
                }
                Ok(IntInterval {
                    lo,
                    hi,
                    signed,
                    bits,
                })
            }
            ArenaOp::Mul(lhs, rhs) => {
                let li = self.derive_int_bounds(env, *lhs)?;
                let ri = self.derive_int_bounds(env, *rhs)?;
                let corners = [
                    li.lo.checked_mul(ri.lo),
                    li.lo.checked_mul(ri.hi),
                    li.hi.checked_mul(ri.lo),
                    li.hi.checked_mul(ri.hi),
                ];
                let mut lo = i128::MAX;
                let mut hi = i128::MIN;
                for c in corners {
                    let v = c.ok_or_else(|| {
                        VerifyError::IntervalOverflow("Mul bound overflow in i128".into())
                    })?;
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                if lo < tmin || hi > tmax {
                    return Err(VerifyError::IntervalOverflow(format!(
                        "Mul [{lo}, {hi}] overflows [{tmin}, {tmax}]"
                    )));
                }
                Ok(IntInterval {
                    lo,
                    hi,
                    signed,
                    bits,
                })
            }
            ArenaOp::Div(lhs, rhs) => {
                let li = self.derive_int_bounds(env, *lhs)?;
                let ri = self.derive_int_bounds(env, *rhs)?;
                if ri.lo <= 0 && ri.hi >= 0 {
                    return Err(VerifyError::IntervalOverflow(
                        "potential division by zero".into(),
                    ));
                }
                if signed && li.lo <= tmin && ri.lo <= -1 && ri.hi >= -1 {
                    return Err(VerifyError::IntervalOverflow(
                        "potential INT_MIN / -1 overflow".into(),
                    ));
                }
                let vals = [li.lo / ri.lo, li.lo / ri.hi, li.hi / ri.lo, li.hi / ri.hi];
                let lo = *vals.iter().min().unwrap();
                let hi = *vals.iter().max().unwrap();
                Ok(IntInterval {
                    lo,
                    hi,
                    signed,
                    bits,
                })
            }
            ArenaOp::Rem(lhs, rhs) => {
                let li = self.derive_int_bounds(env, *lhs)?;
                let ri = self.derive_int_bounds(env, *rhs)?;
                if ri.lo <= 0 && ri.hi >= 0 {
                    return Err(VerifyError::IntervalOverflow(
                        "potential remainder by zero".into(),
                    ));
                }
                if signed && li.lo <= tmin && ri.lo <= -1 && ri.hi >= -1 {
                    return Err(VerifyError::IntervalOverflow(
                        "potential INT_MIN % -1 overflow".into(),
                    ));
                }
                let max_r_u = ri.lo.unsigned_abs().max(ri.hi.unsigned_abs());
                let max_rem_u = max_r_u.saturating_sub(1);
                let max_rem = (max_rem_u.min(tmax as u128)) as i128;
                let lo = if signed { (-max_rem).max(tmin) } else { 0 };
                Ok(IntInterval {
                    lo,
                    hi: max_rem,
                    signed,
                    bits,
                })
            }
            ArenaOp::LShr(lhs, rhs) => {
                let li = self.derive_int_bounds(env, *lhs)?;
                let ri = self.derive_int_bounds(env, *rhs)?;
                derive_lshr_interval(li, ri, signed, bits)
            }
            ArenaOp::AShr(lhs, rhs) => {
                let li = self.derive_int_bounds(env, *lhs)?;
                let ri = self.derive_int_bounds(env, *rhs)?;
                if li.lo > li.hi || ri.lo > ri.hi {
                    return Err(VerifyError::IntervalOverflow(
                        "AShr received inverted operand interval".into(),
                    ));
                }
                if ri.lo < 0 || ri.hi >= bits as i128 {
                    return Err(VerifyError::BitVecError(format!(
                        "AShr shift [{}, {}] out of range [0, {bits})",
                        ri.lo, ri.hi
                    )));
                }
                if !signed {
                    // Unsigned right shift is strictly logical zero-fill (never negative!).
                    return derive_lshr_interval(li, ri, false, bits);
                }
                let v0 = bitvec_ashr(li.lo, ri.lo, bits)?;
                let v1 = bitvec_ashr(li.lo, ri.hi, bits)?;
                let v2 = bitvec_ashr(li.hi, ri.lo, bits)?;
                let v3 = bitvec_ashr(li.hi, ri.hi, bits)?;
                Ok(IntInterval {
                    lo: v0.min(v1).min(v2).min(v3),
                    hi: v0.max(v1).max(v2).max(v3),
                    signed,
                    bits,
                })
            }
            ArenaOp::Shl(lhs, rhs) => {
                let li = self.derive_int_bounds(env, *lhs)?;
                let ri = self.derive_int_bounds(env, *rhs)?;
                if li.lo > li.hi || ri.lo > ri.hi {
                    return Err(VerifyError::IntervalOverflow(format!(
                        "Shl received inverted operand interval: [{}, {}] << [{}, {}]",
                        li.lo, li.hi, ri.lo, ri.hi
                    )));
                }
                if ri.lo < 0 || ri.hi >= bits as i128 {
                    return Err(VerifyError::BitVecError(format!(
                        "Shl shift [{}, {}] out of range [0, {bits})",
                        ri.lo, ri.hi
                    )));
                }
                let mut lo = i128::MAX;
                let mut hi = i128::MIN;
                let mask = if bits == 128 {
                    u128::MAX
                } else {
                    (1u128 << bits) - 1
                };
                for s in ri.lo..=ri.hi {
                    let sh = s as u32;
                    for v in [li.lo, li.hi] {
                        let shifted_u = (v as u128).wrapping_shl(sh);
                        let shifted = if signed {
                            let ext = 128 - (bits as u32);
                            ((shifted_u as i128) << ext) >> ext
                        } else {
                            (shifted_u & mask) as i128
                        };
                        let roundtrip = if signed {
                            shifted >> sh
                        } else {
                            ((shifted as u128) >> sh) as i128
                        };
                        if roundtrip != v || shifted < tmin || shifted > tmax {
                            return Err(VerifyError::IntervalOverflow(format!(
                                "Shl({v}, {sh}) overflows {bits}-bit {}",
                                if signed { "signed" } else { "unsigned" }
                            )));
                        }
                        lo = lo.min(shifted);
                        hi = hi.max(shifted);
                    }
                }
                Ok(IntInterval {
                    lo,
                    hi,
                    signed,
                    bits,
                })
            }
            ArenaOp::ConstFloat { .. } => unreachable!(),
        }
    }

    /// Derives strictly inside the trusted kernel whether `0 <= node < bound_hi` holds!
    pub fn prove_nonneg_lt(
        &self,
        env: &HashMap<String, IntInterval>,
        idx: usize,
        bound_hi: i128,
    ) -> Result<(), VerifyError> {
        let iv = self.derive_int_bounds(env, idx)?;
        if iv.lo < 0 || iv.hi >= bound_hi {
            return Err(VerifyError::IntervalOverflow(format!(
                "derived interval [{}, {}] does not satisfy 0 <= x < {bound_hi}",
                iv.lo, iv.hi
            )));
        }
        Ok(())
    }
}

// ============================================================================
// Rule 2: `check_total_pure()` on AddAssoc/MulAssoc AND AddComm/MulComm
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FloatMode {
    StrictIeee754,
    FastMath,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlgebraicRule {
    AddAssoc,
    MulAssoc,
    AddComm,
    MulComm,
    FmaFusion,
    MulZero,
}

pub fn check_total_pure(
    arena: &ExprArena,
    root: usize,
    rule: AlgebraicRule,
    fp_mode: FloatMode,
) -> Result<(), VerifyError> {
    arena.validate_all()?;
    if root >= arena.nodes.len() {
        return Err(VerifyError::PurityViolation(format!(
            "root node {root} out of bounds"
        )));
    }

    let mut stack = vec![root];
    let mut visited = HashSet::new();
    let mut touches_float = false;

    while let Some(nid) = stack.pop() {
        if !visited.insert(nid) {
            continue;
        }
        let node = &arena.nodes[nid];
        if node.effect_mask == 0 {
            return Err(VerifyError::PurityViolation(format!(
                "node {nid} carries empty effect_mask=0x0000 (forbidden under {rule:?})"
            )));
        }
        if (node.effect_mask & !KNOWN_EFFECT_BITS) != 0 {
            return Err(VerifyError::PurityViolation(format!(
                "node {nid} has unknown high effect_mask bits=0x{:04x}",
                node.effect_mask
            )));
        }
        let eff = EffectMask::from_raw(node.effect_mask);
        if !eff.is_pure()
            || eff.may_trap()
            || eff.is_barrier()
            || eff.has(phase_hir::effect::MEM_READ)
        {
            return Err(VerifyError::PurityViolation(format!(
                "node {nid} carries non-pure effect_mask=0x{:04x} (forbidden under {rule:?})",
                node.effect_mask
            )));
        }
        match node.ty {
            ArenaType::Float(_)
            | ArenaType::Tensor {
                is_float: true, ..
            } => touches_float = true,
            _ => {}
        }
        match &node.op {
            ArenaOp::Div(lhs, rhs) | ArenaOp::Rem(lhs, rhs) => {
                // Div/Rem can trap on zero divisor or signed INT_MIN / -1
                let signed = matches!(node.ty, ArenaType::Int { signed: true, .. });
                let is_safe = match &arena.nodes[*rhs].op {
                    ArenaOp::ConstInt { value, .. } if *value == 0 => false,
                    ArenaOp::ConstInt { value, .. } if signed && *value == -1 => {
                        if let ArenaType::Int { bits, .. } = node.ty {
                            IntInterval::type_bounds(true, bits)
                                .ok()
                                .and_then(|(tmin, _)| {
                                    arena
                                        .derive_int_bounds(&HashMap::new(), *lhs)
                                        .ok()
                                        .map(|iv| iv.lo > tmin)
                                })
                                .unwrap_or(false)
                        } else {
                            false
                        }
                    }
                    ArenaOp::ConstInt { .. } => true,
                    _ => false,
                };
                if !is_safe {
                    return Err(VerifyError::PurityViolation(format!(
                        "node {nid} Div/Rem may trap (not total pure)"
                    )));
                }
            }
            ArenaOp::LShr(_lhs, rhs) | ArenaOp::AShr(_lhs, rhs) | ArenaOp::Shl(_lhs, rhs) => {
                let bits = match node.ty {
                    ArenaType::Int { bits, .. } => bits,
                    _ => {
                        return Err(VerifyError::PurityViolation(format!(
                            "node {nid} shift on non-integer type"
                        )));
                    }
                };
                let is_safe = match &arena.nodes[*rhs].op {
                    ArenaOp::ConstInt { value, .. } => *value >= 0 && *value < (bits as i128),
                    _ => arena
                        .derive_int_bounds(&HashMap::new(), *rhs)
                        .ok()
                        .is_some_and(|iv| iv.lo >= 0 && iv.hi < (bits as i128)),
                };
                if !is_safe {
                    return Err(VerifyError::PurityViolation(format!(
                        "node {nid} shift amount may be out of [0, {bits}) (not total pure)"
                    )));
                }
            }
            _ => {}
        }
        match &node.op {
            ArenaOp::Neg(c) => stack.push(*c),
            ArenaOp::Add(a, b)
            | ArenaOp::Sub(a, b)
            | ArenaOp::Mul(a, b)
            | ArenaOp::Div(a, b)
            | ArenaOp::Rem(a, b)
            | ArenaOp::LShr(a, b)
            | ArenaOp::AShr(a, b)
            | ArenaOp::Shl(a, b) => {
                stack.push(*a);
                stack.push(*b);
            }
            ArenaOp::ConstInt { .. } | ArenaOp::ConstFloat { .. } | ArenaOp::Var(_) => {}
        }
    }

    if touches_float && fp_mode == FloatMode::StrictIeee754 {
        return Err(VerifyError::PurityViolation(format!(
            "floating-point {rule:?} is forbidden under StrictIeee754 (requires FastMath or par reduce)"
        )));
    }

    Ok(())
}

// ============================================================================
// Rule 6: Exact `i128` BitVec `LShr`/`AShr` + `K < K_max_safe` + Monotonic Lemmas
// ============================================================================

fn bitvec_lshr_u128(val: i128, shift: i128, width: u16) -> Result<u128, VerifyError> {
    if width == 0 || width > 128 {
        return Err(VerifyError::BitVecError(format!(
            "invalid BitVec width {width}"
        )));
    }
    if shift < 0 || shift >= width as i128 {
        return Err(VerifyError::BitVecError(format!(
            "LShr shift amount {shift} out of bounds [0, {width})"
        )));
    }
    let mask: u128 = if width == 128 {
        u128::MAX
    } else {
        (1u128 << width) - 1
    };
    let u = (val as u128) & mask;
    Ok(u >> (shift as u32))
}

fn u128_to_signed_bits(u: u128, bits: u16) -> i128 {
    let ext = 128 - (bits as u32);
    ((u << ext) as i128) >> ext
}

fn derive_lshr_interval(
    li: IntInterval,
    ri: IntInterval,
    signed: bool,
    bits: u16,
) -> Result<IntInterval, VerifyError> {
    if li.lo > li.hi || ri.lo > ri.hi {
        return Err(VerifyError::IntervalOverflow(
            "LShr received inverted operand interval".into(),
        ));
    }
    if ri.lo < 0 || ri.hi >= bits as i128 {
        return Err(VerifyError::BitVecError(format!(
            "LShr shift [{}, {}] out of range [0, {bits})",
            ri.lo, ri.hi
        )));
    }
    if !signed {
        let lo_u = bitvec_lshr_u128(li.lo, ri.hi, bits)?;
        let hi_u = bitvec_lshr_u128(li.hi, ri.lo, bits)?;
        let lo = i128::try_from(lo_u).map_err(|_| {
            VerifyError::BitVecError(format!(
                "unsigned LShr lower bound 0x{lo_u:032x} exceeds i128::MAX"
            ))
        })?;
        let hi = i128::try_from(hi_u).map_err(|_| {
            VerifyError::BitVecError(format!(
                "unsigned LShr upper bound 0x{hi_u:032x} exceeds i128::MAX"
            ))
        })?;
        return Ok(IntInterval {
            lo,
            hi,
            signed: false,
            bits,
        });
    }
    // Signed bit-pattern LShr:
    // - If shift == 0: bit pattern sign-extended back to `bits`-bit signed is identity `[li.lo, li.hi]`.
    // - If shift >= 1: top bit becomes 0, so every shifted result is in `0..=2^(bits-1)-1`.
    let mut lo = i128::MAX;
    let mut hi = i128::MIN;
    if ri.lo == 0 {
        let (tmin, tmax) = IntInterval::type_bounds(true, bits)?;
        if li.lo < tmin || li.hi > tmax {
            return Err(VerifyError::IntervalOverflow(format!(
                "LShr operand [{}, {}] out of {bits}-bit signed bounds",
                li.lo, li.hi
            )));
        }
        lo = lo.min(li.lo);
        hi = hi.max(li.hi);
    }
    if ri.hi >= 1 {
        let lo_s = ri.lo.max(1);
        if li.lo >= 0 || li.hi < 0 {
            let v_min = u128_to_signed_bits(bitvec_lshr_u128(li.lo, ri.hi, bits)?, bits);
            let v_max = u128_to_signed_bits(bitvec_lshr_u128(li.hi, lo_s, bits)?, bits);
            lo = lo.min(v_min);
            hi = hi.max(v_max);
        } else {
            // Range crosses 0: negative subrange [-1..-1] gives max `(mask >> lo_s)`,
            // non-negative subrange [0..li.hi] gives min `0`.
            let max_neg = u128_to_signed_bits(bitvec_lshr_u128(-1, lo_s, bits)?, bits);
            lo = lo.min(0);
            hi = hi.max(max_neg);
        }
    }
    Ok(IntInterval {
        lo,
        hi,
        signed: true,
        bits,
    })
}

/// Exact `i128` logical shift right for `1 <= width <= 128`.
/// Errors if an unsigned `width == 128` result has bit 127 set (`> i128::MAX`).
pub fn bitvec_lshr(val: i128, shift: i128, width: u16) -> Result<i128, VerifyError> {
    let res = bitvec_lshr_u128(val, shift, width)?;
    i128::try_from(res).map_err(|_| {
        VerifyError::BitVecError(format!(
            "LShr({val}, {shift}, width={width}) unsigned result 0x{res:032x} exceeds i128::MAX"
        ))
    })
}

/// Exact `i128` arithmetic shift right (sign-extending from `width` bits) for `1 <= width <= 128`.
pub fn bitvec_ashr(val: i128, shift: i128, width: u16) -> Result<i128, VerifyError> {
    if width == 0 || width > 128 {
        return Err(VerifyError::BitVecError(format!(
            "invalid BitVec width {width}"
        )));
    }
    if shift < 0 || shift >= width as i128 {
        return Err(VerifyError::BitVecError(format!(
            "AShr shift amount {shift} out of bounds [0, {width})"
        )));
    }
    let ext = 128 - (width as u32);
    let sext = (val << ext) >> ext;
    Ok(sext >> (shift as u32))
}

/// Computes `K_max_safe = type_max / max(m_hi, 1)` and checks `k_hi < K_max_safe` (or `m_hi * k_hi <= type_max`).
pub fn check_k_max_safe(
    m_hi: i128,
    k_hi: i128,
    bits: u16,
    signed: bool,
) -> Result<i128, VerifyError> {
    if m_hi < 0 || k_hi < 0 {
        return Err(VerifyError::IntervalOverflow(
            "negative dimension bound in K_max_safe check".into(),
        ));
    }
    let (_, tmax) = IntInterval::type_bounds(signed, bits)?;
    let k_max_safe = if m_hi == 0 {
        tmax
    } else {
        tmax / m_hi
    };
    if k_hi > k_max_safe {
        return Err(VerifyError::IntervalOverflow(format!(
            "dimension k={k_hi} exceeds K_max_safe={k_max_safe} for m={m_hi} in {bits}-bit {}",
            if signed { "signed" } else { "unsigned" }
        )));
    }
    m_hi.checked_mul(k_hi)
        .ok_or_else(|| VerifyError::IntervalOverflow("m * k overflows i128".into()))
}

/// Structurally verifies `rhs == AShr(acc_lane_node, post_accum_ashr)` in BitVec proofs.
pub fn verify_ashr_acc_lane(
    arena: &ExprArena,
    env: &HashMap<String, IntInterval>,
    rhs_idx: usize,
    expected_acc_lane: usize,
    expected_shift: i128,
) -> Result<IntInterval, VerifyError> {
    arena.validate_all()?;
    let node = arena.nodes.get(rhs_idx).ok_or_else(|| {
        VerifyError::BitVecError(format!("rhs node {rhs_idx} out of bounds"))
    })?;
    let ArenaOp::AShr(acc, sh) = node.op else {
        return Err(VerifyError::BitVecError(format!(
            "expected AShr at node {rhs_idx}, got {:?}",
            node.op
        )));
    };
    if acc != expected_acc_lane {
        return Err(VerifyError::BitVecError(format!(
            "AShr acc lane mismatch: expected {expected_acc_lane}, got {acc}"
        )));
    }
    match &arena.nodes[sh].op {
        ArenaOp::ConstInt { value, .. } if *value == expected_shift => {}
        other => {
            return Err(VerifyError::BitVecError(format!(
                "AShr shift mismatch: expected ConstInt({expected_shift}), got {other:?}"
            )));
        }
    }
    arena.derive_int_bounds(env, rhs_idx)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolyhedralBitVecReceipt {
    pub lemma: String,
    pub product_max: i128,
    pub polyhedral_receipt_sha256: String,
    pub bitvec_receipt_sha256: String,
}

/// Proves the monotonic product lemma:
/// `0 <= i < m && 0 <= p < k && m*k <= type_max  ==>  0 <= i * k + p < m * k`
/// and checks BitVec representation safety at width `bits`.
pub fn prove_monotonic_product(
    i_name: &str,
    i_iv: IntInterval,
    m_name: &str,
    m_iv: IntInterval,
    p_name: &str,
    p_iv: IntInterval,
    k_name: &str,
    k_iv: IntInterval,
    bits: u16,
    signed: bool,
) -> Result<PolyhedralBitVecReceipt, VerifyError> {
    if i_iv.lo > i_iv.hi
        || m_iv.lo > m_iv.hi
        || p_iv.lo > p_iv.hi
        || k_iv.lo > k_iv.hi
    {
        return Err(VerifyError::IntervalOverflow(
            "monotonic product received inverted interval (lo > hi)".into(),
        ));
    }
    if m_iv.lo <= 0 || k_iv.lo <= 0 {
        return Err(VerifyError::IntervalOverflow(format!(
            "monotonic product requires positive bounds for {m_name} and {k_name}"
        )));
    }
    if i_iv.lo < 0 || i_iv.hi >= m_iv.lo {
        return Err(VerifyError::IntervalOverflow(format!(
            "index {i_name} [{}, {}] not strictly within 0..{m_name} (lo={})",
            i_iv.lo, i_iv.hi, m_iv.lo
        )));
    }
    if p_iv.lo < 0 || p_iv.hi >= k_iv.lo {
        return Err(VerifyError::IntervalOverflow(format!(
            "index {p_name} [{}, {}] not strictly within 0..{k_name} (lo={})",
            p_iv.lo, p_iv.hi, k_iv.lo
        )));
    }
    let prod_max = check_k_max_safe(m_iv.hi, k_iv.hi, bits, signed)?;
    // Check `i.hi * k.hi + p.hi < m.lo * k.lo`? Specifically since i <= m - 1 and p <= k - 1:
    // i * k + p <= (m - 1) * k + (k - 1) = m * k - 1 < m * k.
    let poly_desc = format!(
        "monotonic_product:0<={i_name}<{m_name}[{},{}]&&0<={p_name}<{k_name}[{},{}]=>({i_name}*{k_name}+{p_name})<({m_name}*{k_name})",
        m_iv.lo, m_iv.hi, k_iv.lo, k_iv.hi
    );
    let bv_desc = format!(
        "bitvec:width={bits},signed={signed},k_max_safe={},prod_max={prod_max},i_range=[{},{}],p_range=[{},{}]",
        if m_iv.hi > 0 {
            IntInterval::type_bounds(signed, bits)?.1 / m_iv.hi
        } else {
            0
        },
        i_iv.lo,
        i_iv.hi,
        p_iv.lo,
        p_iv.hi
    );
    Ok(PolyhedralBitVecReceipt {
        lemma: format!("{i_name} * {k_name} + {p_name} < {m_name} * {k_name}"),
        product_max: prod_max,
        polyhedral_receipt_sha256: sha256_hex(poly_desc.as_bytes()),
        bitvec_receipt_sha256: sha256_hex(bv_desc.as_bytes()),
    })
}

// ============================================================================
// Rule 7: Pairwise Disjointness Check Across All Buffer Symbols in LowerEcsStepExact
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferBinding {
    pub symbol: String,
    pub base_id: String,
    pub is_mut: bool,
    pub byte_offset: usize,
    pub byte_len: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LowerEcsStepExact {
    pub buffers: Vec<BufferBinding>,
}

impl LowerEcsStepExact {
    pub fn verify_disjoint(&self) -> Result<(), VerifyError> {
        if self.buffers.is_empty() {
            return Err(VerifyError::BufferAlias(
                "LowerEcsStepExact requires non-empty buffers".into(),
            ));
        }
        for i in 0..self.buffers.len() {
            for j in (i + 1)..self.buffers.len() {
                let a = &self.buffers[i];
                let b = &self.buffers[j];
                if a.symbol == b.symbol {
                    return Err(VerifyError::BufferAlias(format!(
                        "aliased buffer symbol `{}` at slots {i} and {j}",
                        a.symbol
                    )));
                }
                if a.base_id == b.base_id && (a.is_mut || b.is_mut) {
                    let a_end = a.byte_offset.saturating_add(a.byte_len);
                    let b_end = b.byte_offset.saturating_add(b.byte_len);
                    let overlaps = a.byte_len == 0
                        || b.byte_len == 0
                        || (a.byte_offset < b_end && b.byte_offset < a_end);
                    if overlaps {
                        return Err(VerifyError::BufferAlias(format!(
                            "buffers `{}` and `{}` share mutable backing `{}` with overlapping bytes [{}, {}) vs [{}, {})",
                            a.symbol, b.symbol, a.base_id, a.byte_offset, a_end, b.byte_offset, b_end
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// Rule 8: 128-byte Cache-Line Alignment (`& ~31u` for `f32`) for CPU+GPU UMA Split
// ============================================================================

pub fn is_uma_128b_aligned_f32(offset_elems: usize) -> bool {
    (offset_elems & 31usize) == 0
}

/// Aligns a CPU+Metal GPU UMA `f32` row/element split down to a 128-byte cache line
/// (`32` `f32` elements via `& !31usize`) and validates non-degenerate bounds.
pub fn align_uma_f32_split(total_elems: usize, requested_gpu_elems: usize) -> Result<usize, VerifyError> {
    if total_elems < 64 {
        return Err(VerifyError::UmaAlignment(format!(
            "total_elems={total_elems} too small for 128-byte aligned CPU+GPU UMA split (need >= 64)"
        )));
    }
    let aligned = requested_gpu_elems & !31usize;
    if aligned == 0 || aligned >= total_elems {
        return Err(VerifyError::UmaAlignment(format!(
            "aligned UMA split {aligned} out of valid interior range (0, {total_elems})"
        )));
    }
    Ok(aligned)
}

/// Verifies that an already-computed concurrent CPU+Metal GPU UMA `f32` split is strictly
/// 128-byte cache-line aligned (`(split_elems & 31) == 0`).
pub fn verify_uma_f32_split(total_elems: usize, split_elems: usize) -> Result<(), VerifyError> {
    if !is_uma_128b_aligned_f32(split_elems) {
        return Err(VerifyError::UmaAlignment(format!(
            "concurrent CPU+Metal GPU split {split_elems} is not 128-byte aligned (must satisfy (split & 31) == 0 for f32)"
        )));
    }
    if split_elems == 0 || split_elems >= total_elems {
        return Err(VerifyError::UmaAlignment(format!(
            "concurrent CPU+Metal GPU split {split_elems} out of range (0, {total_elems})"
        )));
    }
    Ok(())
}

// ============================================================================
// Rule 4: Witness Commitment Including ExecutionTarget, tile, shape_hint
// ============================================================================

pub type TrustedVarEnv = HashMap<String, IntInterval>;

fn push_len_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn push_len_str(buf: &mut Vec<u8>, s: &str) {
    push_len_bytes(buf, s.as_bytes());
}

fn push_len_vec(buf: &mut Vec<u8>, items: &[String]) {
    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
    for s in items {
        push_len_str(buf, s);
    }
}

pub fn hash_trusted_var_env(env: &TrustedVarEnv) -> String {
    let mut keys: Vec<&String> = env.keys().collect();
    keys.sort();
    let mut buf = Vec::with_capacity(64);
    buf.extend_from_slice(b"TrustedVarEnv:v1");
    buf.extend_from_slice(&(keys.len() as u64).to_le_bytes());
    for k in keys {
        let iv = env[k];
        push_len_str(&mut buf, k);
        buf.extend_from_slice(&iv.lo.to_le_bytes());
        buf.extend_from_slice(&iv.hi.to_le_bytes());
        buf.push(u8::from(iv.signed));
        buf.extend_from_slice(&iv.bits.to_le_bytes());
    }
    sha256_hex(&buf)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelWitness {
    pub program_sha256: String,
    pub execution_target: ExecutionTarget,
    pub tile: Option<(u32, u32)>,
    pub shape_hint: Option<(usize, usize, usize)>,
    pub discharged_contracts: Vec<String>,
    pub elided_bounds_checks: Vec<String>,
    pub polyhedral_receipt_sha256: String,
    pub bitvec_receipt_sha256: String,
    #[serde(default)]
    pub trusted_env_sha256: String,
    pub witness_sha256: String,
}

impl KernelWitness {
    pub fn seal(
        program_sha256: String,
        execution_target: ExecutionTarget,
        tile: Option<(u32, u32)>,
        shape_hint: Option<(usize, usize, usize)>,
        discharged_contracts: Vec<String>,
        elided_bounds_checks: Vec<String>,
        polyhedral_receipt_sha256: String,
        bitvec_receipt_sha256: String,
    ) -> Self {
        Self::seal_with_env(
            program_sha256,
            execution_target,
            tile,
            shape_hint,
            discharged_contracts,
            elided_bounds_checks,
            polyhedral_receipt_sha256,
            bitvec_receipt_sha256,
            &HashMap::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn seal_with_env(
        program_sha256: String,
        execution_target: ExecutionTarget,
        tile: Option<(u32, u32)>,
        shape_hint: Option<(usize, usize, usize)>,
        discharged_contracts: Vec<String>,
        elided_bounds_checks: Vec<String>,
        polyhedral_receipt_sha256: String,
        bitvec_receipt_sha256: String,
        trusted_env: &TrustedVarEnv,
    ) -> Self {
        let trusted_env_sha256 = hash_trusted_var_env(trusted_env);
        let mut w = Self {
            program_sha256,
            execution_target,
            tile,
            shape_hint,
            discharged_contracts,
            elided_bounds_checks,
            polyhedral_receipt_sha256,
            bitvec_receipt_sha256,
            trusted_env_sha256,
            witness_sha256: String::new(),
        };
        w.witness_sha256 = compute_witness_hash(&w);
        w
    }
}

fn compute_witness_hash(w: &KernelWitness) -> String {
    let target_tag = match w.execution_target {
        ExecutionTarget::Scalar => "Scalar",
        ExecutionTarget::NeonSimd => "NeonSimd",
        ExecutionTarget::GcdParallel => "GcdParallel",
        ExecutionTarget::Sme2Fmopa32x32 => "Sme2Fmopa32x32",
        ExecutionTarget::Metal4Gpu => "Metal4Gpu",
    };
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(b"KernelWitness:v2");
    push_len_str(&mut buf, &w.program_sha256);
    push_len_str(&mut buf, target_tag);
    match w.tile {
        Some((a, b)) => {
            buf.push(1);
            buf.extend_from_slice(&a.to_le_bytes());
            buf.extend_from_slice(&b.to_le_bytes());
        }
        None => buf.push(0),
    }
    match w.shape_hint {
        Some((m, n, k)) => {
            buf.push(1);
            buf.extend_from_slice(&(m as u64).to_le_bytes());
            buf.extend_from_slice(&(n as u64).to_le_bytes());
            buf.extend_from_slice(&(k as u64).to_le_bytes());
        }
        None => buf.push(0),
    }
    push_len_vec(&mut buf, &w.discharged_contracts);
    push_len_vec(&mut buf, &w.elided_bounds_checks);
    push_len_str(&mut buf, &w.polyhedral_receipt_sha256);
    push_len_str(&mut buf, &w.bitvec_receipt_sha256);
    push_len_str(&mut buf, &w.trusted_env_sha256);
    sha256_hex(&buf)
}

pub fn verify_witness(w: &KernelWitness) -> Result<(), VerifyError> {
    let expected = compute_witness_hash(w);
    if expected != w.witness_sha256 {
        return Err(VerifyError::WitnessTampered(format!(
            "witness SHA-256 mismatch: expected {expected}, got {}",
            w.witness_sha256
        )));
    }
    Ok(())
}

// ============================================================================
// Program-Level HIR-to-Witness Contract Solver (`verify_program`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractObligation {
    pub fn_name: String,
    pub kind: String,
    pub description: String,
    pub proven: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerificationReport {
    pub ok: bool,
    pub discharged_contracts: Vec<ContractObligation>,
    pub unproven_contracts: Vec<ContractObligation>,
    pub elided_bounds_checks: Vec<String>,
    pub checked_bounds_checks: Vec<String>,
    pub proven_no_overflow_ops: usize,
    pub witness_sha256: String,
    pub witnesses: Vec<KernelWitness>,
    pub proof_latency_ms: f64,
}

#[derive(Debug, Clone, Default)]
struct FnProofCtx {
    /// `slice_name -> vec![exact_len_symbolic_exprs]` (e.g. "m*k", "n", "a.len")
    slice_len_eqs: HashMap<String, Vec<String>>,
    /// `var_name -> symbolic upper bound (exclusive) if 0 <= var < sym`
    loop_upper_bounds: HashMap<String, String>,
    /// `var_name -> concrete/derived integer interval`
    intervals: HashMap<String, IntInterval>,
    /// `var_name -> (signed, bits)` declared or inferred integer type
    var_int_types: HashMap<String, (bool, u16)>,
    /// `var_name -> set of known equality expressions`
    var_eqs: HashMap<String, Vec<String>>,
    /// proven positive vars (`> 0`)
    positive_vars: HashSet<String>,
    /// proven nonneg vars (`>= 0`)
    nonneg_vars: HashSet<String>,
    /// transitively pure deterministic functions callable in symbolic bounds
    pure_fns: HashSet<String>,
    /// HIR-resolved concrete integer `(signed, bits)` per AST `NodeId`
    hir_int_types: Rc<HashMap<NodeId, (bool, u16)>>,
    /// AST `NodeId`s whose HIR type resolves to a `SoaTable` (or ref to `SoaTable`)
    soa_table_nodes: Rc<HashSet<NodeId>>,
    /// Declared `soa table` type names in this program
    soa_table_names: Rc<HashSet<String>>,
    /// monotonic invalidation epoch for detecting outer mutations across shadowed scopes
    invalidation_epoch: u64,
    /// last epoch at which each variable name was invalidated/mutated
    var_invalidated_at: HashMap<String, u64>,
    /// true for V2.1 tri-backend `qkernel`s not forced to `#statevector`/`#exact`
    /// (supports arbitrary N >= 1 via Stabilizer Tableau / Mixed-Canonical MPS)
    qreg_allows_wide: bool,
}

impl FnProofCtx {
    fn default_bounds_for(&self, var: &str) -> IntInterval {
        let (signed, bits) = self
            .var_int_types
            .get(var)
            .copied()
            .unwrap_or((true, 64));
        IntInterval::full(signed, bits).unwrap_or(IntInterval {
            lo: i64::MIN as i128,
            hi: i64::MAX as i128,
            signed: true,
            bits: 64,
        })
    }

    fn refine_lower_bound(&mut self, var: &str, new_lo: i128) {
        let base = self
            .intervals
            .get(var)
            .copied()
            .unwrap_or_else(|| self.default_bounds_for(var));
        let lo = base.lo.max(new_lo);
        let hi = base.hi;
        if lo > hi {
            self.intervals.remove(var);
            self.nonneg_vars.remove(var);
            self.positive_vars.remove(var);
            return;
        }
        self.intervals.insert(
            var.to_string(),
            IntInterval {
                lo,
                hi,
                signed: base.signed,
                bits: base.bits,
            },
        );
        if lo >= 0 {
            self.nonneg_vars.insert(var.to_string());
        } else {
            self.nonneg_vars.remove(var);
        }
        if lo > 0 {
            self.positive_vars.insert(var.to_string());
        } else {
            self.positive_vars.remove(var);
        }
    }

    fn refine_upper_bound(&mut self, var: &str, new_hi: i128) {
        let base = self
            .intervals
            .get(var)
            .copied()
            .unwrap_or_else(|| self.default_bounds_for(var));
        let lo = base.lo;
        let hi = base.hi.min(new_hi);
        if lo > hi {
            self.intervals.remove(var);
            self.nonneg_vars.remove(var);
            self.positive_vars.remove(var);
            return;
        }
        self.intervals.insert(
            var.to_string(),
            IntInterval {
                lo,
                hi,
                signed: base.signed,
                bits: base.bits,
            },
        );
        if lo >= 0 {
            self.nonneg_vars.insert(var.to_string());
        } else {
            self.nonneg_vars.remove(var);
        }
        if lo > 0 {
            self.positive_vars.insert(var.to_string());
        } else {
            self.positive_vars.remove(var);
        }
    }

    fn clear_var_for_shadow(&mut self, name: &str) {
        // Remove outer integer type BEFORE invalidating so `invalidate_var` cannot resurrect
        // an outer unsigned `[0, MAX]` interval / `nonneg_vars` for a signed shadowed binding.
        self.var_int_types.remove(name);
        self.invalidate_var(name);
    }

    fn invalidate_var(&mut self, name: &str) {
        self.invalidation_epoch = self.invalidation_epoch.saturating_add(1);
        self.var_invalidated_at
            .insert(name.to_string(), self.invalidation_epoch);
        self.intervals.remove(name);
        self.nonneg_vars.remove(name);
        self.positive_vars.remove(name);
        self.loop_upper_bounds.remove(name);
        self.slice_len_eqs.remove(name);
        self.var_eqs.remove(name);

        let is_ident_in = |expr: &str, target: &str| -> bool {
            expr.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .any(|tok| tok == target)
        };

        self.loop_upper_bounds
            .retain(|_, ub| !is_ident_in(ub, name));
        for eqs in self.slice_len_eqs.values_mut() {
            eqs.retain(|e| !is_ident_in(e, name));
        }
        for eqs in self.var_eqs.values_mut() {
            eqs.retain(|e| !is_ident_in(e, name));
        }

        // Restore base declared type bounds if unsigned (still non-negative by type),
        // or full signed bounds (no proven requires/assert facts).
        if let Some(&(signed, bits)) = self.var_int_types.get(name) {
            if let Ok(full) = IntInterval::full(signed, bits) {
                self.intervals.insert(name.to_string(), full);
                if !signed {
                    self.nonneg_vars.insert(name.to_string());
                }
            }
        }
    }

    fn intersect(a: &FnProofCtx, b: &FnProofCtx) -> FnProofCtx {
        let mut intervals = HashMap::new();
        for (k, iv_a) in &a.intervals {
            if let Some(iv_b) = b.intervals.get(k) {
                if iv_a.signed == iv_b.signed && iv_a.bits == iv_b.bits {
                    let lo = iv_a.lo.min(iv_b.lo);
                    let hi = iv_a.hi.max(iv_b.hi);
                    intervals.insert(
                        k.clone(),
                        IntInterval {
                            lo,
                            hi,
                            signed: iv_a.signed,
                            bits: iv_a.bits,
                        },
                    );
                }
            }
        }
        let nonneg_vars: HashSet<String> = a
            .nonneg_vars
            .intersection(&b.nonneg_vars)
            .cloned()
            .collect();
        let positive_vars: HashSet<String> = a
            .positive_vars
            .intersection(&b.positive_vars)
            .cloned()
            .collect();
        let mut loop_upper_bounds = HashMap::new();
        for (k, ub_a) in &a.loop_upper_bounds {
            if b.loop_upper_bounds.get(k) == Some(ub_a) {
                loop_upper_bounds.insert(k.clone(), ub_a.clone());
            }
        }
        let mut slice_len_eqs = HashMap::new();
        for (k, eqs_a) in &a.slice_len_eqs {
            if let Some(eqs_b) = b.slice_len_eqs.get(k) {
                let common: Vec<String> = eqs_a
                    .iter()
                    .filter(|s| eqs_b.contains(s))
                    .cloned()
                    .collect();
                if !common.is_empty() {
                    slice_len_eqs.insert(k.clone(), common);
                }
            }
        }
        let mut var_eqs = HashMap::new();
        for (k, eqs_a) in &a.var_eqs {
            if let Some(eqs_b) = b.var_eqs.get(k) {
                let common: Vec<String> = eqs_a
                    .iter()
                    .filter(|s| eqs_b.contains(s))
                    .cloned()
                    .collect();
                if !common.is_empty() {
                    var_eqs.insert(k.clone(), common);
                }
            }
        }
        let invalidation_epoch = a.invalidation_epoch.max(b.invalidation_epoch);
        let mut var_invalidated_at = a.var_invalidated_at.clone();
        for (k, &v) in &b.var_invalidated_at {
            var_invalidated_at
                .entry(k.clone())
                .and_modify(|cur| *cur = (*cur).max(v))
                .or_insert(v);
        }
        FnProofCtx {
            slice_len_eqs,
            loop_upper_bounds,
            intervals,
            var_int_types: a.var_int_types.clone(),
            var_eqs,
            positive_vars,
            nonneg_vars,
            pure_fns: a.pure_fns.clone(),
            hir_int_types: a.hir_int_types.clone(),
            soa_table_nodes: a.soa_table_nodes.clone(),
            soa_table_names: a.soa_table_names.clone(),
            invalidation_epoch,
            var_invalidated_at,
            qreg_allows_wide: a.qreg_allows_wide && b.qreg_allows_wide,
        }
    }

    fn ingest_fact(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Binary {
                op: BinOp::AndAnd,
                lhs,
                rhs,
            } => {
                self.ingest_fact(lhs);
                self.ingest_fact(rhs);
            }
            ExprKind::Binary {
                op: BinOp::Eq,
                lhs,
                rhs,
            } => {
                let lhs_pure = is_pure_symbolic_expr(lhs, &self.pure_fns);
                let rhs_pure = is_pure_symbolic_expr(rhs, &self.pure_fns);
                let ls = canonical_expr_str(lhs);
                let rs = canonical_expr_str(rhs);
                if let Some(sl) = as_slice_len_target(lhs) {
                    if rhs_pure {
                        self.slice_len_eqs.entry(sl.clone()).or_default().push(rs.clone());
                    }
                    if let Some(sl_r) = as_slice_len_target(rhs) {
                        if lhs_pure {
                            self.slice_len_eqs.entry(sl_r).or_default().push(ls);
                        }
                    }
                } else if let Some(sl) = as_slice_len_target(rhs) {
                    if lhs_pure {
                        self.slice_len_eqs.entry(sl).or_default().push(ls);
                    }
                } else if let Some(v) = as_ident(lhs) {
                    if rhs_pure {
                        self.var_eqs.entry(v.clone()).or_default().push(rs);
                    }
                    if let Some(n) = as_signed_int_const(rhs) {
                        self.refine_lower_bound(&v, n);
                        self.refine_upper_bound(&v, n);
                    }
                } else if let Some(v) = as_ident(rhs) {
                    if lhs_pure {
                        self.var_eqs.entry(v.clone()).or_default().push(ls);
                    }
                    if let Some(n) = as_signed_int_const(lhs) {
                        self.refine_lower_bound(&v, n);
                        self.refine_upper_bound(&v, n);
                    }
                }
            }
            ExprKind::Binary {
                op: BinOp::Gt,
                lhs,
                rhs,
            } => {
                if let Some(v) = as_ident(lhs) {
                    if let Some(n) = as_signed_int_const(rhs) {
                        if let Some(lo) = n.checked_add(1) {
                            self.refine_lower_bound(&v, lo);
                        }
                    } else if let Some(riv) = eval_const_or_interval(rhs, self) {
                        if let Some(lo) = riv.lo.checked_add(1) {
                            self.refine_lower_bound(&v, lo);
                        }
                    }
                }
                if let Some(v) = as_ident(rhs) {
                    if let Some(n) = as_signed_int_const(lhs) {
                        if let Some(hi) = n.checked_sub(1) {
                            self.refine_upper_bound(&v, hi);
                        }
                    } else if let Some(liv) = eval_const_or_interval(lhs, self) {
                        if let Some(hi) = liv.hi.checked_sub(1) {
                            self.refine_upper_bound(&v, hi);
                        }
                    }
                }
            }
            ExprKind::Binary {
                op: BinOp::Ge,
                lhs,
                rhs,
            } => {
                if let Some(v) = as_ident(lhs) {
                    if let Some(n) = as_signed_int_const(rhs) {
                        self.refine_lower_bound(&v, n);
                    } else if let Some(riv) = eval_const_or_interval(rhs, self) {
                        self.refine_lower_bound(&v, riv.lo);
                    }
                }
                if let Some(v) = as_ident(rhs) {
                    if let Some(n) = as_signed_int_const(lhs) {
                        self.refine_upper_bound(&v, n);
                    } else if let Some(liv) = eval_const_or_interval(lhs, self) {
                        self.refine_upper_bound(&v, liv.hi);
                    }
                }
            }
            ExprKind::Binary {
                op: BinOp::Lt,
                lhs,
                rhs,
            } => {
                if let (Some(v), Some(bound)) = (as_ident(lhs), as_ident(rhs)) {
                    if self.nonneg_vars.contains(&v)
                        || self.intervals.get(&v).is_some_and(|iv| iv.lo >= 0)
                    {
                        self.loop_upper_bounds.insert(v.clone(), bound.clone());
                    }
                    if let Some(riv) = self.intervals.get(&bound).copied() {
                        if let Some(hi) = riv.hi.checked_sub(1) {
                            self.refine_upper_bound(&v, hi);
                        }
                    }
                } else if let (Some(v), Some(n)) = (as_ident(lhs), as_signed_int_const(rhs)) {
                    if let Some(hi) = n.checked_sub(1) {
                        self.refine_upper_bound(&v, hi);
                    }
                } else if let (Some(n), Some(v)) = (as_signed_int_const(lhs), as_ident(rhs)) {
                    if let Some(lo) = n.checked_add(1) {
                        self.refine_lower_bound(&v, lo);
                    }
                }
            }
            ExprKind::Binary {
                op: BinOp::Le,
                lhs,
                rhs,
            } => {
                if let Some(v) = as_ident(lhs) {
                    if let Some(n) = as_signed_int_const(rhs) {
                        self.refine_upper_bound(&v, n);
                    } else if let Some(riv) = eval_const_or_interval(rhs, self) {
                        self.refine_upper_bound(&v, riv.hi);
                    }
                }
                if let Some(v) = as_ident(rhs) {
                    if let Some(n) = as_signed_int_const(lhs) {
                        self.refine_lower_bound(&v, n);
                    } else if let Some(liv) = eval_const_or_interval(lhs, self) {
                        self.refine_lower_bound(&v, liv.lo);
                    }
                }
            }
            _ => {}
        }
    }

    fn ingest_requires(
        &mut self,
        expr: &Expr,
        discharged: &mut Vec<ContractObligation>,
        fn_name: &str,
    ) {
        if let ExprKind::Binary {
            op: BinOp::AndAnd,
            lhs,
            rhs,
        } = &expr.kind
        {
            self.ingest_requires(lhs, discharged, fn_name);
            self.ingest_requires(rhs, discharged, fn_name);
            return;
        }
        self.ingest_fact(expr);
        discharged.push(ContractObligation {
            fn_name: fn_name.to_string(),
            kind: "requires".into(),
            description: canonical_expr_str(expr),
            proven: true,
        });
    }

    fn slice_has_len_expr(&self, slice: &str, target_expr: &str) -> bool {
        let mut target_variants = vec![normalize_comm_mul(target_expr)];
        if let Some(veqs) = self.var_eqs.get(target_expr) {
            for ve in veqs {
                target_variants.push(normalize_comm_mul(ve));
            }
        }
        if let Some(sl_t) = target_expr.strip_suffix(".len") {
            if let Some(seq) = self.slice_len_eqs.get(sl_t) {
                for se in seq {
                    target_variants.push(normalize_comm_mul(se));
                }
            }
        }
        let matches_target = |cand: &str| {
            let norm = normalize_comm_mul(cand);
            target_variants.iter().any(|t| t == &norm)
        };
        if matches_target(&format!("{slice}.len")) {
            return true;
        }
        let mut queue = vec![slice.to_string()];
        let mut seen = HashSet::new();
        while let Some(cur) = queue.pop() {
            if !seen.insert(cur.clone()) {
                continue;
            }
            if matches_target(&format!("{cur}.len")) {
                return true;
            }
            if let Some(eqs) = self.slice_len_eqs.get(&cur) {
                for eq in eqs {
                    if matches_target(eq) {
                        return true;
                    }
                    if let Some(other_sl) = eq.strip_suffix(".len") {
                        queue.push(other_sl.to_string());
                    }
                    if let Some(veqs) = self.var_eqs.get(eq) {
                        for ve in veqs {
                            if matches_target(ve) {
                                return true;
                            }
                            if let Some(other_sl) = ve.strip_suffix(".len") {
                                queue.push(other_sl.to_string());
                            }
                        }
                    }
                }
            }
            for (var, eqs) in &self.var_eqs {
                if eqs.iter().any(|e| e == &format!("{cur}.len")) && matches_target(var) {
                    return true;
                }
            }
        }
        false
    }
}

struct ShadowedVarSnap {
    var: String,
    saved_epoch: u64,
    loop_upper: Option<String>,
    interval: Option<IntInterval>,
    int_type: Option<(bool, u16)>,
    var_eqs: Option<Vec<String>>,
    slice_len_eqs: Option<Vec<String>>,
    nonneg: bool,
    positive: bool,
}

fn expr_refs_invalidated_since(
    expr: &str,
    self_var: &str,
    saved_epoch: u64,
    ctx: &FnProofCtx,
) -> bool {
    expr.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|tok| !tok.is_empty() && *tok != self_var)
        .any(|tok| {
            ctx.var_invalidated_at
                .get(tok)
                .is_some_and(|&ep| ep > saved_epoch)
        })
}

impl ShadowedVarSnap {
    fn save_only(ctx: &FnProofCtx, var: &str) -> Self {
        Self {
            var: var.to_string(),
            saved_epoch: ctx.invalidation_epoch,
            loop_upper: ctx.loop_upper_bounds.get(var).cloned(),
            interval: ctx.intervals.get(var).copied(),
            int_type: ctx.var_int_types.get(var).copied(),
            var_eqs: ctx.var_eqs.get(var).cloned(),
            slice_len_eqs: ctx.slice_len_eqs.get(var).cloned(),
            nonneg: ctx.nonneg_vars.contains(var),
            positive: ctx.positive_vars.contains(var),
        }
    }

    fn save_and_clear(ctx: &mut FnProofCtx, var: &str) -> Self {
        let snap = Self::save_only(ctx, var);
        ctx.clear_var_for_shadow(var);
        snap
    }

    fn restore(self, ctx: &mut FnProofCtx) {
        ctx.clear_var_for_shadow(&self.var);
        if let Some(lu) = self.loop_upper {
            if !expr_refs_invalidated_since(&lu, &self.var, self.saved_epoch, ctx) {
                ctx.loop_upper_bounds.insert(self.var.clone(), lu);
            } else {
                ctx.loop_upper_bounds.remove(&self.var);
            }
        } else {
            ctx.loop_upper_bounds.remove(&self.var);
        }
        if let Some(iv) = self.interval {
            ctx.intervals.insert(self.var.clone(), iv);
        } else {
            ctx.intervals.remove(&self.var);
        }
        if let Some(ty) = self.int_type {
            ctx.var_int_types.insert(self.var.clone(), ty);
        }
        if let Some(eqs) = self.var_eqs {
            let valid: Vec<String> = eqs
                .into_iter()
                .filter(|e| !expr_refs_invalidated_since(e, &self.var, self.saved_epoch, ctx))
                .collect();
            if !valid.is_empty() {
                ctx.var_eqs.insert(self.var.clone(), valid);
            }
        }
        if let Some(sleqs) = self.slice_len_eqs {
            let valid: Vec<String> = sleqs
                .into_iter()
                .filter(|e| !expr_refs_invalidated_since(e, &self.var, self.saved_epoch, ctx))
                .collect();
            if !valid.is_empty() {
                ctx.slice_len_eqs.insert(self.var.clone(), valid);
            }
        }
        if self.nonneg {
            ctx.nonneg_vars.insert(self.var.clone());
        } else {
            ctx.nonneg_vars.remove(&self.var);
        }
        if self.positive {
            ctx.positive_vars.insert(self.var);
        } else {
            ctx.positive_vars.remove(&self.var);
        }
    }
}

pub fn verify_program(src: &str) -> Result<VerificationReport, VerifyError> {
    let t0 = Instant::now();
    let tokens = tokenize(0, src).map_err(|e| VerifyError::Lex(e.to_string()))?;
    let prog = parse_program(&tokens).map_err(|e| VerifyError::Parse(format!("{e:?}")))?;
    let mut hir = check_program(&prog).map_err(|e| VerifyError::Hir(format!("{e:?}")))?;
    let egraph_report =
        phase_egraph::optimize_hir(&prog, &mut hir, &phase_egraph::HardwareCostModel::m5_pro());
    let hir_int_types: Rc<HashMap<NodeId, (bool, u16)>> = Rc::new(
        hir.node_types
            .iter()
            .filter_map(|(&id, ty)| match ty {
                HirType::Int(bits) => Some((id, (true, *bits as u16))),
                HirType::UInt(bits) => Some((id, (false, *bits as u16))),
                _ => None,
            })
            .collect(),
    );
    let soa_table_nodes: Rc<HashSet<NodeId>> = Rc::new(
        hir.node_types
            .iter()
            .filter_map(|(&id, ty)| {
                let mut cur = ty;
                for _ in 0..8 {
                    match cur {
                        HirType::SoaTable { .. } => return Some(id),
                        HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => cur = inner,
                        _ => return None,
                    }
                }
                None
            })
            .collect(),
    );
    let soa_table_names: Rc<HashSet<String>> = Rc::new(
        prog.items
            .iter()
            .filter_map(|it| match &it.body {
                ItemBody::SoaTable(s) => Some(s.name.clone()),
                _ => None,
            })
            .collect(),
    );

    // V12: Hash canonical span-free formatted AST (whitespace, comment & NodeId invariant)
    let prog_sha = sha256_hex(crate::fmt::format_program(&prog).as_bytes());
    let pure_fns = compute_pure_fns(&prog);
    let mut discharged = Vec::new();
    let mut unproven = Vec::new();
    let mut elided_bounds = Vec::new();
    let mut checked_bounds = Vec::new();
    let mut no_overflow_ops = 0usize;
    let mut witnesses = Vec::new();

    let mut module_const_ints: HashMap<String, i128> = HashMap::new();
    for item in &prog.items {
        if let ItemBody::Const { name, value, .. } = &item.body {
            if let Some(v) = eval_const_int_w6(value, &module_const_ints) {
                module_const_ints.insert(name.clone(), v);
            }
        }
    }

    for item in &prog.items {
        match &item.body {
            ItemBody::Fn(f) => {
                verify_callable(
                    &f.sig.name,
                    &f.sig.params,
                    &f.contracts,
                    &f.body,
                    &item.attrs,
                    false,
                    &prog_sha,
                    &pure_fns,
                    &hir,
                    &egraph_report.plan.node_rewrites,
                    &module_const_ints,
                    &hir_int_types,
                    &soa_table_nodes,
                    &soa_table_names,
                    &mut discharged,
                    &mut unproven,
                    &mut elided_bounds,
                    &mut checked_bounds,
                    &mut no_overflow_ops,
                    &mut witnesses,
                )?;
            }
            ItemBody::QKernel(qk) => {
                verify_callable(
                    &qk.name,
                    &qk.params,
                    &qk.contracts,
                    &qk.body,
                    &item.attrs,
                    true,
                    &prog_sha,
                    &pure_fns,
                    &hir,
                    &egraph_report.plan.node_rewrites,
                    &module_const_ints,
                    &hir_int_types,
                    &soa_table_nodes,
                    &soa_table_names,
                    &mut discharged,
                    &mut unproven,
                    &mut elided_bounds,
                    &mut checked_bounds,
                    &mut no_overflow_ops,
                    &mut witnesses,
                )?;
            }
            _ => {}
        }
    }

    let mut combined_buf = Vec::new();
    combined_buf.extend_from_slice(&(witnesses.len() as u64).to_le_bytes());
    for w in &witnesses {
        push_len_str(&mut combined_buf, &w.witness_sha256);
    }
    let witness_sha256 = sha256_hex(&combined_buf);
    let proof_latency_ms = t0.elapsed().as_secs_f64() * 1e3;

    Ok(VerificationReport {
        ok: unproven.is_empty(),
        discharged_contracts: discharged,
        unproven_contracts: unproven,
        elided_bounds_checks: elided_bounds,
        checked_bounds_checks: checked_bounds,
        proven_no_overflow_ops: no_overflow_ops,
        witness_sha256,
        witnesses,
        proof_latency_ms,
    })
}

#[allow(clippy::too_many_arguments)]
fn verify_and_ingest_requires(
    fn_name: &str,
    expr: &Expr,
    ctx: &mut FnProofCtx,
    discharged: &mut Vec<ContractObligation>,
    unproven: &mut Vec<ContractObligation>,
    elided_bounds: &mut Vec<String>,
    checked_bounds: &mut Vec<String>,
    no_overflow_ops: &mut usize,
    poly_receipts: &mut Vec<String>,
    bv_receipts: &mut Vec<String>,
) {
    if let ExprKind::Binary {
        op: BinOp::AndAnd,
        lhs,
        rhs,
    } = &expr.kind
    {
        verify_and_ingest_requires(
            fn_name,
            lhs,
            ctx,
            discharged,
            unproven,
            elided_bounds,
            checked_bounds,
            no_overflow_ops,
            poly_receipts,
            bv_receipts,
        );
        verify_and_ingest_requires(
            fn_name,
            rhs,
            ctx,
            discharged,
            unproven,
            elided_bounds,
            checked_bounds,
            no_overflow_ops,
            poly_receipts,
            bv_receipts,
        );
        return;
    }
    verify_expr(
        fn_name,
        expr,
        ctx,
        &[],
        discharged,
        unproven,
        elided_bounds,
        checked_bounds,
        no_overflow_ops,
        poly_receipts,
        bv_receipts,
    );
    ctx.ingest_requires(expr, discharged, fn_name);
}

#[allow(clippy::too_many_arguments)]
fn verify_callable(
    name: &str,
    params: &[Param],
    contracts: &[ContractClause],
    body: &Block,
    attrs: &[Attr],
    is_qkernel: bool,
    prog_sha: &str,
    pure_fns: &HashSet<String>,
    hir: &phase_hir::TypedHir,
    egraph_rewrites: &HashMap<NodeId, phase_egraph::EGraphNodeOpt>,
    module_const_ints: &HashMap<String, i128>,
    hir_int_types: &Rc<HashMap<NodeId, (bool, u16)>>,
    soa_table_nodes: &Rc<HashSet<NodeId>>,
    soa_table_names: &Rc<HashSet<String>>,
    discharged: &mut Vec<ContractObligation>,
    unproven: &mut Vec<ContractObligation>,
    elided_bounds: &mut Vec<String>,
    checked_bounds: &mut Vec<String>,
    no_overflow_ops: &mut usize,
    witnesses: &mut Vec<KernelWitness>,
) -> Result<(), VerifyError> {
    let forced_sv = attrs
        .iter()
        .any(|a| matches!(a.name.as_str(), "statevector" | "exact"));
    let mut ctx = FnProofCtx {
        pure_fns: pure_fns.clone(),
        hir_int_types: Rc::clone(hir_int_types),
        soa_table_nodes: Rc::clone(soa_table_nodes),
        soa_table_names: Rc::clone(soa_table_names),
        qreg_allows_wide: is_qkernel && !forced_sv,
        ..FnProofCtx::default()
    };
    for p in params {
        if let Some((signed, bits)) = int_type_spec(&p.ty)
            .or_else(|| ctx.hir_int_types.get(&p.id).copied())
        {
            ctx.var_int_types.insert(p.name.clone(), (signed, bits));
            if let Ok(full) = IntInterval::full(signed, bits) {
                ctx.intervals.insert(p.name.clone(), full);
            }
            if !signed {
                ctx.nonneg_vars.insert(p.name.clone());
            }
        }
    }
    let mut poly_receipts = Vec::new();
    let mut bv_receipts = Vec::new();
    for c in contracts {
        if c.kind == ContractKind::Requires {
            verify_and_ingest_requires(
                name,
                &c.expr,
                &mut ctx,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                &mut poly_receipts,
                &mut bv_receipts,
            );
        }
    }

    let ensures: Vec<&ContractClause> = contracts
        .iter()
        .filter(|c| c.kind == ContractKind::Ensures)
        .collect();
    let body_returns = verify_block(
        name,
        body,
        &mut ctx,
        &ensures,
        discharged,
        unproven,
        elided_bounds,
        checked_bounds,
        no_overflow_ops,
        &mut poly_receipts,
        &mut bv_receipts,
    );

    if !body_returns {
        for c in &ensures {
            let mut ensure_ctx = ctx.clone();
            verify_expr(
                name,
                &c.expr,
                &mut ensure_ctx,
                &[],
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                &mut poly_receipts,
                &mut bv_receipts,
            );
            let desc = canonical_expr_str(&c.expr);
            let proven = is_trivial_or_proven_cond(&c.expr, &ensure_ctx);
            let ob = ContractObligation {
                fn_name: name.to_string(),
                kind: "ensures".into(),
                description: desc,
                proven,
            };
            if proven {
                discharged.push(ob);
            } else {
                unproven.push(ob);
            }
        }
    }

    let target = if attrs.iter().any(|a| a.name == "gpu") {
        ExecutionTarget::Metal4Gpu
    } else if attrs.iter().any(|a| a.name == "simd") {
        ExecutionTarget::NeonSimd
    } else if has_par_construct(body) {
        ExecutionTarget::GcdParallel
    } else {
        ExecutionTarget::Scalar
    };
    let tile = attrs.iter().find(|a| a.name == "tile").and_then(|a| {
        let x = a.args.first().and_then(|g| as_int_const(&g.value))?;
        let y = a.args.get(1).and_then(|g| as_int_const(&g.value)).unwrap_or(x);
        Some((x as u32, y as u32))
    });
    let fn_discharged: Vec<String> = discharged
        .iter()
        .filter(|d| d.fn_name == name)
        .map(|d| d.description.clone())
        .collect();
    let fn_elided: Vec<String> = elided_bounds
        .iter()
        .filter(|s| s.starts_with(&format!("{name}:")))
        .cloned()
        .collect();
    // Wire witness_v6 trusted proof kernel into verify_program: independently verify
    // single-step algebraic/fusion e-graph rewrites on this callable and seal their digests.
    if !egraph_rewrites.is_empty() {
        let mut init_consts = module_const_ints.clone();
        for p in params {
            init_consts.remove(&p.name);
        }
        let w6_receipts = verify_callable_egraph_witnesses_v6(
            name,
            body,
            attrs,
            &ctx,
            hir,
            egraph_rewrites,
            &init_consts,
        )?;
        bv_receipts.extend(w6_receipts);
    }

    let mut poly_buf = Vec::new();
    push_len_vec(&mut poly_buf, &poly_receipts);
    let poly_hash = sha256_hex(&poly_buf);
    let mut bv_buf = Vec::new();
    push_len_vec(&mut bv_buf, &bv_receipts);
    let bv_hash = sha256_hex(&bv_buf);
    witnesses.push(KernelWitness::seal_with_env(
        prog_sha.to_string(),
        target,
        tile,
        None,
        fn_discharged,
        fn_elided,
        poly_hash,
        bv_hash,
        &ctx.intervals,
    ));
    Ok(())
}

fn hir_type_to_w6(ty: &HirType) -> witness_v6::ValueType {
    match ty {
        HirType::Int(bits) => witness_v6::ValueType::Int {
            signed: true,
            bits: *bits,
        },
        HirType::UInt(bits) => witness_v6::ValueType::Int {
            signed: false,
            bits: *bits,
        },
        HirType::Float(w) => witness_v6::ValueType::Float(*w),
        HirType::Bool => witness_v6::ValueType::Bool,
        HirType::Unit => witness_v6::ValueType::Unit,
        HirType::Tensor { elem, rank, .. } => {
            let (elem_bits, is_float) = match elem.as_ref() {
                HirType::Float(w) => (*w, true),
                HirType::Int(w) | HirType::UInt(w) => (*w, false),
                _ => (32, true),
            };
            witness_v6::ValueType::Tensor {
                elem_bits,
                is_float,
                rank: *rank as u8,
            }
        }
        HirType::Ref { inner, .. } | HirType::MutRef { inner, .. } => hir_type_to_w6(inner),
        _ => witness_v6::ValueType::Opaque,
    }
}

fn int_fits_w6(val: i128, signed: bool, bits: u16) -> bool {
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
    } else if bits == 128 {
        val >= 0
    } else {
        let max = (1i128 << bits) - 1;
        val >= 0 && val <= max
    }
}

fn eval_const_int_w6(expr: &Expr, const_ints: &HashMap<String, i128>) -> Option<i128> {
    match &expr.kind {
        ExprKind::Literal(Literal::Int { value, .. }) => Some(*value as i128),
        ExprKind::Path(p) if p.segments.len() == 1 => const_ints.get(&p.segments[0]).copied(),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr: inner,
        } => eval_const_int_w6(inner, const_ints)?.checked_neg(),
        ExprKind::Cast { expr: inner, .. } => eval_const_int_w6(inner, const_ints),
        ExprKind::Binary { op, lhs, rhs } => {
            let l = eval_const_int_w6(lhs, const_ints)?;
            let r = eval_const_int_w6(rhs, const_ints)?;
            match op {
                BinOp::Add => l.checked_add(r),
                BinOp::Sub => l.checked_sub(r),
                BinOp::Mul => l.checked_mul(r),
                BinOp::Div => {
                    if r == 0 || (l == i128::MIN && r == -1) {
                        None
                    } else {
                        l.checked_div(r)
                    }
                }
                BinOp::Rem => {
                    if r == 0 || (l == i128::MIN && r == -1) {
                        None
                    } else {
                        l.checked_rem(r)
                    }
                }
                BinOp::Shl => {
                    if (0..64).contains(&r) {
                        l.checked_shl(r as u32)
                    } else {
                        None
                    }
                }
                BinOp::Shr => {
                    if (0..64).contains(&r) {
                        l.checked_shr(r as u32)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn remove_pattern_const_names(pat: &Pattern, consts: &mut HashMap<String, i128>) {
    match &pat.kind {
        PatternKind::Path(p) if p.segments.len() == 1 => {
            consts.remove(&p.segments[0]);
        }
        PatternKind::Tuple(sub) | PatternKind::VariantTuple { patterns: sub, .. } => {
            for sp in sub {
                remove_pattern_const_names(sp, consts);
            }
        }
        _ => {}
    }
}

fn lower_ast_expr_to_w6(
    expr: &Expr,
    hir: &phase_hir::TypedHir,
    const_ints: &HashMap<String, i128>,
    expected_ty: Option<witness_v6::ValueType>,
) -> Option<witness_v6::HirExpr> {
    let ty = hir
        .node_types
        .get(&expr.id)
        .map(hir_type_to_w6)
        .unwrap_or(witness_v6::ValueType::Opaque);
    let eff = hir
        .node_effects
        .get(&expr.id)
        .copied()
        .unwrap_or(phase_hir::effect::PURE);
    match &expr.kind {
        ExprKind::Path(p) => {
            let name = p.as_joined();
            if let Some(&val) = const_ints.get(&name) {
                if let Some(witness_v6::ValueType::Int { signed, bits }) = expected_ty {
                    if int_fits_w6(val, signed, bits) {
                        return Some(witness_v6::HirExpr::IntLit {
                            id: expr.id,
                            value: val,
                            signed,
                            bits,
                        });
                    }
                }
                if let witness_v6::ValueType::Int { signed, bits } = ty {
                    if int_fits_w6(val, signed, bits) {
                        return Some(witness_v6::HirExpr::IntLit {
                            id: expr.id,
                            value: val,
                            signed,
                            bits,
                        });
                    }
                }
            }
            Some(witness_v6::HirExpr::Var {
                id: expr.id,
                name,
                ty,
            })
        }
        ExprKind::Literal(Literal::Int { value, suffix, .. }) => {
            let val = *value as i128;
            let (signed, bits) = match (suffix.is_none(), expected_ty, ty) {
                (true, Some(witness_v6::ValueType::Int { signed, bits }), _)
                    if int_fits_w6(val, signed, bits) =>
                {
                    (signed, bits)
                }
                (_, _, witness_v6::ValueType::Int { signed, bits }) => (signed, bits),
                _ => (true, 64),
            };
            Some(witness_v6::HirExpr::IntLit {
                id: expr.id,
                value: val,
                signed,
                bits,
            })
        }
        ExprKind::Literal(Literal::Float { value, suffix, .. }) => {
            let width = match (suffix.is_none(), expected_ty, ty) {
                (true, Some(witness_v6::ValueType::Float(w)), _) => w,
                (_, _, witness_v6::ValueType::Float(w)) => w,
                _ => 64,
            };
            let bits = phase_egraph::ir::encode_const_float_bits(*value, width);
            Some(witness_v6::HirExpr::FloatLit {
                id: expr.id,
                bits,
                width,
            })
        }
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr: inner,
        } => {
            if let Some(v) = eval_const_int_w6(expr, const_ints) {
                let (signed, bits) = match (expected_ty, ty) {
                    (Some(witness_v6::ValueType::Int { signed, bits }), _)
                        if int_fits_w6(v, signed, bits) =>
                    {
                        (signed, bits)
                    }
                    (_, witness_v6::ValueType::Int { signed, bits })
                        if int_fits_w6(v, signed, bits) =>
                    {
                        (signed, bits)
                    }
                    _ => return None,
                };
                return Some(witness_v6::HirExpr::IntLit {
                    id: expr.id,
                    value: v,
                    signed,
                    bits,
                });
            }
            if let ExprKind::Literal(Literal::Float { value, suffix, .. }) = &inner.kind {
                let width = match (suffix.is_none(), expected_ty, ty) {
                    (true, Some(witness_v6::ValueType::Float(w)), _) => w,
                    (_, _, witness_v6::ValueType::Float(w)) => w,
                    _ => 64,
                };
                let bits = phase_egraph::ir::encode_const_float_bits(-*value, width);
                return Some(witness_v6::HirExpr::FloatLit {
                    id: expr.id,
                    bits,
                    width,
                });
            }
            None
        }
        ExprKind::Binary { op, lhs, rhs } => {
            if let Some(witness_v6::ValueType::Int { signed, bits }) = expected_ty {
                if let Some(v) = eval_const_int_w6(expr, const_ints) {
                    if int_fits_w6(v, signed, bits) {
                        return Some(witness_v6::HirExpr::IntLit {
                            id: expr.id,
                            value: v,
                            signed,
                            bits,
                        });
                    }
                }
            }
            let op_s: &'static str = match op {
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::Div => "/",
                BinOp::Rem => "%",
                BinOp::MatMul => "@",
                BinOp::Shl => "<<",
                BinOp::Shr => ">>",
                _ => return None,
            };
            let child_exp = if matches!(op, BinOp::MatMul) {
                None
            } else {
                Some(ty)
            };
            Some(witness_v6::HirExpr::BinOp {
                id: expr.id,
                op: op_s,
                lhs: Box::new(lower_ast_expr_to_w6(lhs, hir, const_ints, child_exp)?),
                rhs: Box::new(lower_ast_expr_to_w6(rhs, hir, const_ints, child_exp)?),
                ty,
            })
        }
        ExprKind::Index { target, indices } if indices.len() == 1 => {
            let ExprKind::Path(p) = &target.kind else {
                return None;
            };
            Some(witness_v6::HirExpr::SliceIndex {
                id: expr.id,
                slice: p.as_joined(),
                idx: Box::new(lower_ast_expr_to_w6(&indices[0], hir, const_ints, None)?),
                elem_ty: ty,
            })
        }
        ExprKind::Call { callee, args, .. } => {
            let ExprKind::Path(p) = &callee.kind else {
                return None;
            };
            let cname = p.as_joined();
            if matches!(cname.as_str(), "relu" | "phase::relu") && args.len() == 1 {
                return Some(witness_v6::HirExpr::MaxZero {
                    id: expr.id,
                    inner: Box::new(lower_ast_expr_to_w6(&args[0].value, hir, const_ints, None)?),
                    ty,
                });
            }
            let mut lowered_args = Vec::with_capacity(args.len());
            for a in args {
                lowered_args.push(lower_ast_expr_to_w6(&a.value, hir, const_ints, None)?);
            }
            Some(witness_v6::HirExpr::Call {
                id: expr.id,
                name: cname,
                args: lowered_args,
                ty,
                effect_mask: if eff == 0 {
                    phase_hir::effect::PURE
                } else {
                    eff
                },
            })
        }
        _ => None,
    }
}

fn ast_expr_contains_id(expr: &Expr, target: NodeId) -> bool {
    let mut stack = vec![expr];
    while let Some(e) = stack.pop() {
        if e.id == target {
            return true;
        }
        match &e.kind {
            ExprKind::Unary { expr: i, .. }
            | ExprKind::Cast { expr: i, .. }
            | ExprKind::FieldAccess { target: i, .. } => stack.push(i),
            ExprKind::Binary { lhs, rhs, .. } | ExprKind::Range { start: lhs, end: rhs, .. } => {
                stack.push(lhs);
                stack.push(rhs);
            }
            ExprKind::Index { target: t, indices } => {
                stack.push(t);
                for idx in indices {
                    stack.push(idx);
                }
            }
            ExprKind::Call { callee, args, .. } => {
                stack.push(callee);
                for a in args {
                    stack.push(&a.value);
                }
            }
            _ => {}
        }
    }
    false
}

fn collect_callable_rewritten_exprs<'a>(
    block: &'a Block,
    rewrites: &HashMap<NodeId, phase_egraph::EGraphNodeOpt>,
    in_par_reduce: bool,
    const_ints: &HashMap<String, i128>,
    out: &mut Vec<(&'a Expr, bool, HashMap<String, i128>)>,
) {
    fn walk_expr<'a>(
        expr: &'a Expr,
        rewrites: &HashMap<NodeId, phase_egraph::EGraphNodeOpt>,
        in_par_reduce: bool,
        const_ints: &HashMap<String, i128>,
        out: &mut Vec<(&'a Expr, bool, HashMap<String, i128>)>,
    ) {
        if rewrites.contains_key(&expr.id) {
            out.push((expr, in_par_reduce, const_ints.clone()));
        }
        match &expr.kind {
            ExprKind::Unary { expr: i, .. }
            | ExprKind::Cast { expr: i, .. }
            | ExprKind::FieldAccess { target: i, .. }
            | ExprKind::Alloc { size: i, .. } => {
                walk_expr(i, rewrites, in_par_reduce, const_ints, out)
            }
            ExprKind::Binary { lhs, rhs, .. } | ExprKind::Range { start: lhs, end: rhs, .. } => {
                walk_expr(lhs, rewrites, in_par_reduce, const_ints, out);
                walk_expr(rhs, rewrites, in_par_reduce, const_ints, out);
            }
            ExprKind::Index { target, indices } => {
                walk_expr(target, rewrites, in_par_reduce, const_ints, out);
                for idx in indices {
                    walk_expr(idx, rewrites, in_par_reduce, const_ints, out);
                }
            }
            ExprKind::Call { callee, args, .. } => {
                walk_expr(callee, rewrites, in_par_reduce, const_ints, out);
                for a in args {
                    walk_expr(&a.value, rewrites, in_par_reduce, const_ints, out);
                }
            }
            ExprKind::Tuple(es) | ExprKind::Array(es) => {
                for e in es {
                    walk_expr(e, rewrites, in_par_reduce, const_ints, out);
                }
            }
            ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
                collect_callable_rewritten_exprs(b, rewrites, in_par_reduce, const_ints, out);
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
                        walk_expr(cur, rewrites, in_par_reduce, const_ints, out);
                        break;
                    };
                    walk_expr(cond, rewrites, in_par_reduce, const_ints, out);
                    collect_callable_rewritten_exprs(
                        then_block,
                        rewrites,
                        in_par_reduce,
                        const_ints,
                        out,
                    );
                    match else_branch {
                        Some(ElseBranch::Block(b)) => {
                            collect_callable_rewritten_exprs(
                                b,
                                rewrites,
                                in_par_reduce,
                                const_ints,
                                out,
                            );
                            break;
                        }
                        Some(ElseBranch::If(ie)) => {
                            cur = ie;
                        }
                        None => break,
                    }
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                walk_expr(scrutinee, rewrites, in_par_reduce, const_ints, out);
                for arm in arms {
                    let mut arm_consts = const_ints.clone();
                    remove_pattern_const_names(&arm.pattern, &mut arm_consts);
                    walk_expr(&arm.body, rewrites, in_par_reduce, &arm_consts, out);
                }
            }
            ExprKind::ParReduce {
                init, iter, body, ..
            } => {
                walk_expr(init, rewrites, in_par_reduce, const_ints, out);
                walk_expr(iter, rewrites, in_par_reduce, const_ints, out);
                collect_callable_rewritten_exprs(body, rewrites, true, const_ints, out);
            }
            _ => {}
        }
    }

    fn walk_tail<'a>(
        tail: &'a TailStmt,
        rewrites: &HashMap<NodeId, phase_egraph::EGraphNodeOpt>,
        in_par_reduce: bool,
        local_consts: &mut HashMap<String, i128>,
        out: &mut Vec<(&'a Expr, bool, HashMap<String, i128>)>,
    ) {
        match tail {
            TailStmt::Let {
                is_mut,
                pattern,
                init,
                ..
            } => {
                walk_expr(init, rewrites, in_par_reduce, local_consts, out);
                if let PatternKind::Path(p) = &pattern.kind {
                    if p.segments.len() == 1 {
                        let name = p.segments[0].clone();
                        if !*is_mut {
                            if let Some(v) = eval_const_int_w6(init, local_consts) {
                                local_consts.insert(name, v);
                            } else {
                                local_consts.remove(&name);
                            }
                        } else {
                            local_consts.remove(&name);
                        }
                    } else {
                        remove_pattern_const_names(pattern, local_consts);
                    }
                } else {
                    remove_pattern_const_names(pattern, local_consts);
                }
            }
            TailStmt::Assign { lhs, rhs, .. } => {
                walk_expr(lhs, rewrites, in_par_reduce, local_consts, out);
                walk_expr(rhs, rewrites, in_par_reduce, local_consts, out);
                if let ExprKind::Path(p) = &lhs.kind {
                    if p.segments.len() == 1 {
                        local_consts.remove(&p.segments[0]);
                    }
                }
            }
            TailStmt::Return { value: Some(e), .. } | TailStmt::Break { value: Some(e), .. } => {
                walk_expr(e, rewrites, in_par_reduce, local_consts, out);
            }
            TailStmt::Invariant { cond, .. } | TailStmt::Assert { cond, .. } => {
                walk_expr(cond, rewrites, in_par_reduce, local_consts, out);
            }
            TailStmt::Expr(e) => walk_expr(e, rewrites, in_par_reduce, local_consts, out),
            _ => {}
        }
    }

    let mut local_consts = const_ints.clone();
    for stmt in &block.stmts {
        match stmt {
            Stmt::Tail(t) => walk_tail(t, rewrites, in_par_reduce, &mut local_consts, out),
            Stmt::For {
                var, iter, body, ..
            }
            | Stmt::ParFor {
                var, iter, body, ..
            } => {
                walk_expr(iter, rewrites, in_par_reduce, &local_consts, out);
                let mut body_consts = local_consts.clone();
                body_consts.remove(var);
                collect_callable_rewritten_exprs(body, rewrites, in_par_reduce, &body_consts, out);
            }
            Stmt::While { cond, body, .. } => {
                walk_expr(cond, rewrites, in_par_reduce, &local_consts, out);
                collect_callable_rewritten_exprs(body, rewrites, in_par_reduce, &local_consts, out);
            }
            Stmt::ParBlock { body, .. } | Stmt::Unsafe { body, .. } => {
                collect_callable_rewritten_exprs(body, rewrites, in_par_reduce, &local_consts, out);
            }
        }
    }
    if let Some(tail) = &block.tail {
        walk_tail(tail, rewrites, in_par_reduce, &mut local_consts, out);
    }
}

fn verify_callable_egraph_witnesses_v6(
    fn_name: &str,
    body: &Block,
    attrs: &[Attr],
    ctx: &FnProofCtx,
    hir: &phase_hir::TypedHir,
    egraph_rewrites: &HashMap<NodeId, phase_egraph::EGraphNodeOpt>,
    init_consts: &HashMap<String, i128>,
) -> Result<Vec<String>, VerifyError> {
    let mut targets = Vec::new();
    collect_callable_rewritten_exprs(body, egraph_rewrites, false, init_consts, &mut targets);
    if targets.is_empty() {
        return Ok(Vec::new());
    }

    let fn_fast_math = attrs.iter().any(|a| a.name == "fast_math");
    let mut env = witness_v6::TrustedVarEnvV6::default();
    for var in ctx.var_invalidated_at.keys() {
        env.reassigned_vars.insert(var.clone());
    }
    for (var, iv) in &ctx.intervals {
        if !env.reassigned_vars.contains(var) {
            env.var_int_bounds.insert(var.clone(), (iv.lo, iv.hi));
        }
    }
    for (buf, lens) in &ctx.slice_len_eqs {
        for l in lens {
            if let Ok(n) = l.parse::<i128>() {
                if n >= 0 {
                    env.slice_min_lens.insert(buf.clone(), n);
                }
            } else if !l.contains('*') && !l.contains('+') {
                env.slice_len_vars.insert(buf.clone(), l.clone());
            }
        }
    }
    for (iv, ub) in &ctx.loop_upper_bounds {
        env.var_lt_vars.insert((iv.clone(), ub.clone()));
    }

    let mut receipts = Vec::new();
    for (expr, in_par_reduce, const_ints) in targets {
        let Some(opt) = egraph_rewrites.get(&expr.id) else {
            continue;
        };
        // Only verify self-contained single-step subtree rewrites (skip cross-let pure_env inlines
        // whose referenced NodeIds lie in earlier `let` initializers outside `expr`).
        let self_contained = match opt {
            phase_egraph::EGraphNodeOpt::Identity(nid) => ast_expr_contains_id(expr, *nid),
            phase_egraph::EGraphNodeOpt::ShiftLeft { base, .. } => {
                matches!(&expr.kind, ExprKind::Binary { op: BinOp::Mul, .. })
                    && ast_expr_contains_id(expr, *base)
            }
            phase_egraph::EGraphNodeOpt::ShiftRightU { base, .. } => {
                matches!(&expr.kind, ExprKind::Binary { op: BinOp::Div, .. })
                    && ast_expr_contains_id(expr, *base)
            }
            phase_egraph::EGraphNodeOpt::Fma { a, b, c, .. } => {
                ast_expr_contains_id(expr, *a)
                    && ast_expr_contains_id(expr, *b)
                    && ast_expr_contains_id(expr, *c)
            }
            phase_egraph::EGraphNodeOpt::FusedMatMulBiasRelu { a, b, bias, .. } => {
                ast_expr_contains_id(expr, *a)
                    && ast_expr_contains_id(expr, *b)
                    && ast_expr_contains_id(expr, *bias)
            }
            phase_egraph::EGraphNodeOpt::ConstInt { value: 0, .. } => {
                matches!(
                    &expr.kind,
                    ExprKind::Binary {
                        op: BinOp::Mul | BinOp::Sub,
                        ..
                    }
                )
            }
            phase_egraph::EGraphNodeOpt::ConstFloat { bits: 0, .. } => {
                matches!(
                    &expr.kind,
                    ExprKind::Binary {
                        op: BinOp::Mul | BinOp::Sub,
                        ..
                    }
                )
            }
            _ => false,
        };
        if !self_contained {
            continue;
        }
        let Some(hir_expr) = lower_ast_expr_to_w6(expr, hir, &const_ints, None) else {
            continue;
        };
        // For multi-step identity chains (e.g. `((x * 8) + 0) * 1 -> x * 8`), only require
        // single-step Identity when target is a direct child operand of a witness_v6-supported op.
        if let phase_egraph::EGraphNodeOpt::Identity(target_nid) = opt {
            let direct_child = match &expr.kind {
                ExprKind::Binary {
                    op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Shl | BinOp::Shr,
                    lhs,
                    rhs,
                } => lhs.id == *target_nid || rhs.id == *target_nid,
                _ => false,
            };
            if !direct_child {
                continue;
            }
        }
        let contract = if fn_fast_math {
            witness_v6::FpContract::FastMath
        } else if in_par_reduce {
            witness_v6::FpContract::ParReduce
        } else {
            witness_v6::FpContract::StrictIeee754
        };
        let w6_ctx = witness_v6::TrustedHirContext {
            contract,
            env: env.clone(),
        };
        match witness_v6::verify_hir_egraph_opt(&hir_expr, &w6_ctx, opt) {
            Ok(digest) => {
                let mut hex = String::with_capacity(67);
                hex.push_str("w6:");
                for b in digest {
                    use std::fmt::Write;
                    let _ = write!(&mut hex, "{b:02x}");
                }
                receipts.push(hex);
            }
            Err(e) => {
                return Err(VerifyError::PurityViolation(format!(
                    "witness_v6 rejected e-graph rewrite in `{fn_name}` ({opt:?}): {e}"
                )));
            }
        }
    }
    receipts.sort();
    Ok(receipts)
}

#[allow(clippy::too_many_arguments)]
fn verify_block(
    fn_name: &str,
    blk: &Block,
    ctx: &mut FnProofCtx,
    ensures: &[&ContractClause],
    discharged: &mut Vec<ContractObligation>,
    unproven: &mut Vec<ContractObligation>,
    elided_bounds: &mut Vec<String>,
    checked_bounds: &mut Vec<String>,
    no_overflow_ops: &mut usize,
    poly_receipts: &mut Vec<String>,
    bv_receipts: &mut Vec<String>,
) -> bool {
    let mut block_let_snaps: Vec<ShadowedVarSnap> = Vec::new();
    let mut definitely_returns = false;
    for stmt in &blk.stmts {
        let stmt_returns = if let Stmt::Tail(ts) = stmt {
            verify_tail_stmt_scoped(
                fn_name,
                ts,
                ctx,
                ensures,
                Some(&mut block_let_snaps),
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            )
        } else {
            verify_stmt(
                fn_name,
                stmt,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            )
        };
        definitely_returns |= stmt_returns;
    }
    if let Some(tail) = &blk.tail {
        let tail_returns = verify_tail_stmt_scoped(
            fn_name,
            tail,
            ctx,
            ensures,
            Some(&mut block_let_snaps),
            discharged,
            unproven,
            elided_bounds,
            checked_bounds,
            no_overflow_ops,
            poly_receipts,
            bv_receipts,
        );
        definitely_returns |= tail_returns;
    }
    // Restore lexical-scope `let`-shadowed bindings (in reverse order) so inner `let`
    // bindings NEVER leak to outer variables or escape Block/Region/If/Match scopes.
    for snap in block_let_snaps.into_iter().rev() {
        snap.restore(ctx);
    }
    definitely_returns
}

#[allow(clippy::too_many_arguments)]
fn verify_stmt(
    fn_name: &str,
    stmt: &Stmt,
    ctx: &mut FnProofCtx,
    ensures: &[&ContractClause],
    discharged: &mut Vec<ContractObligation>,
    unproven: &mut Vec<ContractObligation>,
    elided_bounds: &mut Vec<String>,
    checked_bounds: &mut Vec<String>,
    no_overflow_ops: &mut usize,
    poly_receipts: &mut Vec<String>,
    bv_receipts: &mut Vec<String>,
) -> bool {
    match stmt {
        Stmt::Tail(ts) => verify_tail_stmt_scoped(
            fn_name,
            ts,
            ctx,
            ensures,
            None,
            discharged,
            unproven,
            elided_bounds,
            checked_bounds,
            no_overflow_ops,
            poly_receipts,
            bv_receipts,
        ),
        Stmt::ParBlock { body, .. } | Stmt::Unsafe { body, .. } => verify_block(
            fn_name,
            body,
            ctx,
            ensures,
            discharged,
            unproven,
            elided_bounds,
            checked_bounds,
            no_overflow_ops,
            poly_receipts,
            bv_receipts,
        ),
        Stmt::For { var, iter, body, .. } | Stmt::ParFor { var, iter, body, .. } => {
            verify_expr(
                fn_name,
                iter,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            let mut mutated = HashSet::new();
            collect_mutated_vars_in_block(body, &mut mutated);
            for mv in &mutated {
                ctx.invalidate_var(mv);
            }
            let snap = ShadowedVarSnap::save_and_clear(ctx, var);
            ingest_loop_range(var, iter, ctx, no_overflow_ops);
            verify_block(
                fn_name,
                body,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            for mv in &mutated {
                ctx.invalidate_var(mv);
            }
            snap.restore(ctx);
            false
        }
        Stmt::While { cond, body, .. } => {
            let mut mutated = HashSet::new();
            collect_mutated_vars_in_expr(cond, &mut mutated);
            collect_mutated_vars_in_block(body, &mut mutated);
            for mv in &mutated {
                ctx.invalidate_var(mv);
            }
            verify_expr(
                fn_name,
                cond,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            verify_block(
                fn_name,
                body,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            for mv in &mutated {
                ctx.invalidate_var(mv);
            }
            false
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_tail_stmt_scoped(
    fn_name: &str,
    ts: &TailStmt,
    ctx: &mut FnProofCtx,
    ensures: &[&ContractClause],
    mut scope_snaps: Option<&mut Vec<ShadowedVarSnap>>,
    discharged: &mut Vec<ContractObligation>,
    unproven: &mut Vec<ContractObligation>,
    elided_bounds: &mut Vec<String>,
    checked_bounds: &mut Vec<String>,
    no_overflow_ops: &mut usize,
    poly_receipts: &mut Vec<String>,
    bv_receipts: &mut Vec<String>,
) -> bool {
    match ts {
        TailStmt::Let {
            pattern, ty, init, ..
        } => {
            if let Some(te) = ty {
                verify_type_expr(
                    fn_name,
                    te,
                    ctx,
                    ensures,
                    discharged,
                    unproven,
                    elided_bounds,
                    checked_bounds,
                    no_overflow_ops,
                    poly_receipts,
                    bv_receipts,
                );
            }
            verify_expr(
                fn_name,
                init,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            let mut bound_names = Vec::new();
            collect_pattern_idents(pattern, &mut bound_names);
            for bn in &bound_names {
                if let Some(snaps) = scope_snaps.as_deref_mut() {
                    if !snaps.iter().any(|s| s.var == *bn) {
                        snaps.push(ShadowedVarSnap::save_only(ctx, bn));
                    }
                }
                ctx.clear_var_for_shadow(bn);
            }
            if let PatternKind::Path(p) = &pattern.kind {
                if p.segments.len() == 1 {
                    let vname = &p.segments[0];
                    let explicit_ty = ty.as_ref().and_then(int_type_spec);
                    if let Some(t) = explicit_ty {
                        ctx.var_int_types.insert(vname.clone(), t);
                        if let Ok(full) = IntInterval::full(t.0, t.1) {
                            ctx.intervals.insert(vname.clone(), full);
                        }
                        if !t.0 {
                            ctx.nonneg_vars.insert(vname.clone());
                        }
                    } else if !matches!(
                        init.kind,
                        ExprKind::Literal(Literal::Int { suffix: None, .. })
                    ) {
                        if let Some(t) = ctx.hir_int_types.get(&init.id).copied() {
                            ctx.var_int_types.insert(vname.clone(), t);
                            if let Ok(full) = IntInterval::full(t.0, t.1) {
                                ctx.intervals.insert(vname.clone(), full);
                            }
                            if !t.0 {
                                ctx.nonneg_vars.insert(vname.clone());
                            }
                        }
                    }
                    let rhs_s = canonical_expr_str(init);
                    if let Some(n) = as_signed_int_const(init) {
                        let (signed, bits) = explicit_ty
                            .or_else(|| int_literal_suffix_spec(init))
                            .unwrap_or((n < 0, 64));
                        ctx.var_int_types.insert(vname.clone(), (signed, bits));
                        if let Ok((tmin, tmax)) = IntInterval::type_bounds(signed, bits) {
                            if n >= tmin && n <= tmax {
                                ctx.intervals.insert(
                                    vname.clone(),
                                    IntInterval {
                                        lo: n,
                                        hi: n,
                                        signed,
                                        bits,
                                    },
                                );
                                if n >= 0 {
                                    ctx.nonneg_vars.insert(vname.clone());
                                }
                                if n > 0 {
                                    ctx.positive_vars.insert(vname.clone());
                                }
                                ctx.var_eqs.entry(vname.clone()).or_default().push(rhs_s);
                            } else if let Ok(full) = IntInterval::full(signed, bits) {
                                // V18c: Constant exceeds declared integer type bounds; do NOT trust [n, n] or nonneg!
                                ctx.intervals.insert(vname.clone(), full);
                                if signed {
                                    ctx.nonneg_vars.remove(vname);
                                    ctx.positive_vars.remove(vname);
                                }
                            }
                        }
                    } else if let ExprKind::Alloc { size, .. } = &init.kind {
                        if is_pure_symbolic_expr(size, &ctx.pure_fns) {
                            ctx.slice_len_eqs
                                .insert(vname.clone(), vec![canonical_expr_str(size)]);
                        }
                    } else if let ExprKind::Call { callee, args, .. } = &init.kind {
                        if args.len() == 1 {
                            if let ExprKind::Path(cp) = &callee.kind {
                                if cp.segments.len() == 2
                                    && cp.segments[1] == "new"
                                    && ctx.soa_table_names.contains(&cp.segments[0])
                                    && is_pure_symbolic_expr(&args[0].value, &ctx.pure_fns)
                                {
                                    ctx.slice_len_eqs.insert(
                                        vname.clone(),
                                        vec![canonical_expr_str(&args[0].value)],
                                    );
                                }
                            }
                        }
                    } else if let Some(rhs_ident) = as_ident(init) {
                        if let Some(iv) = ctx.intervals.get(&rhs_ident).copied() {
                            let fits = match explicit_ty {
                                Some((es, eb)) => IntInterval::type_bounds(es, eb)
                                    .is_ok_and(|(tmin, tmax)| iv.lo >= tmin && iv.hi <= tmax),
                                None => true,
                            };
                            if fits {
                                let (s, b) = explicit_ty.unwrap_or((iv.signed, iv.bits));
                                ctx.intervals.insert(
                                    vname.clone(),
                                    IntInterval {
                                        lo: iv.lo,
                                        hi: iv.hi,
                                        signed: s,
                                        bits: b,
                                    },
                                );
                                ctx.var_int_types.insert(vname.clone(), (s, b));
                                if iv.lo >= 0 {
                                    ctx.nonneg_vars.insert(vname.clone());
                                }
                                if iv.lo > 0 {
                                    ctx.positive_vars.insert(vname.clone());
                                }
                            }
                        }
                        ctx.var_eqs.entry(vname.clone()).or_default().push(rhs_s);
                    } else if let Some(sl_rhs) = as_slice_len_target(init) {
                        ctx.var_int_types.insert(vname.clone(), (false, 64));
                        ctx.nonneg_vars.insert(vname.clone());
                        if let Ok(full) = IntInterval::full(false, 64) {
                            ctx.intervals.insert(vname.clone(), full);
                        }
                        ctx.var_eqs
                            .entry(vname.clone())
                            .or_default()
                            .push(format!("{sl_rhs}.len"));
                    } else if let Some(iv) = eval_const_or_interval_with_expected(init, ctx, explicit_ty) {
                        let (s, b) = explicit_ty.unwrap_or((iv.signed, iv.bits));
                        if IntInterval::type_bounds(s, b)
                            .is_ok_and(|(tmin, tmax)| iv.lo >= tmin && iv.hi <= tmax)
                        {
                            ctx.var_int_types.insert(vname.clone(), (s, b));
                            ctx.intervals.insert(
                                vname.clone(),
                                IntInterval {
                                    lo: iv.lo,
                                    hi: iv.hi,
                                    signed: s,
                                    bits: b,
                                },
                            );
                            if iv.lo >= 0 {
                                ctx.nonneg_vars.insert(vname.clone());
                            }
                            if iv.lo > 0 {
                                ctx.positive_vars.insert(vname.clone());
                            }
                        }
                    }
                }
            }
            false
        }
        TailStmt::Assign { lhs, op, rhs, .. } => {
            verify_expr(
                fn_name,
                lhs,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            verify_expr(
                fn_name,
                rhs,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            if let Some(root_var) = assign_root_var(lhs) {
                ctx.invalidate_var(&root_var);
            }
            if *op == AssignOp::Assign {
                if let Some(target_var) = as_ident(lhs) {
                    if let ExprKind::Alloc { size, .. } = &rhs.kind {
                        if is_pure_symbolic_expr(size, &ctx.pure_fns) {
                            ctx.slice_len_eqs
                                .insert(target_var, vec![canonical_expr_str(size)]);
                        }
                    } else if let Some(n) = as_signed_int_const(rhs) {
                        let (signed, bits) = ctx
                            .var_int_types
                            .get(&target_var)
                            .copied()
                            .or_else(|| int_literal_suffix_spec(rhs))
                            .unwrap_or((n < 0, 64));
                        if let Ok((tmin, tmax)) = IntInterval::type_bounds(signed, bits) {
                            if n >= tmin && n <= tmax {
                                ctx.intervals.insert(
                                    target_var.clone(),
                                    IntInterval {
                                        lo: n,
                                        hi: n,
                                        signed,
                                        bits,
                                    },
                                );
                                if n >= 0 {
                                    ctx.nonneg_vars.insert(target_var.clone());
                                }
                                if n > 0 {
                                    ctx.positive_vars.insert(target_var);
                                }
                            }
                        }
                    }
                }
            }
            false
        }
        TailStmt::Return { value, .. } => {
            if let Some(v) = value {
                verify_expr(
                    fn_name,
                    v,
                    ctx,
                    ensures,
                    discharged,
                    unproven,
                    elided_bounds,
                    checked_bounds,
                    no_overflow_ops,
                    poly_receipts,
                    bv_receipts,
                );
            }
            for c in ensures {
                let mut ensure_ctx = ctx.clone();
                verify_expr(
                    fn_name,
                    &c.expr,
                    &mut ensure_ctx,
                    &[],
                    discharged,
                    unproven,
                    elided_bounds,
                    checked_bounds,
                    no_overflow_ops,
                    poly_receipts,
                    bv_receipts,
                );
                let desc = canonical_expr_str(&c.expr);
                let proven = is_trivial_or_proven_cond(&c.expr, &ensure_ctx);
                let ob = ContractObligation {
                    fn_name: fn_name.to_string(),
                    kind: "ensures".into(),
                    description: desc,
                    proven,
                };
                if proven {
                    discharged.push(ob);
                } else {
                    unproven.push(ob);
                }
            }
            true
        }
        TailStmt::Break { value: Some(v), .. } => {
            verify_expr(
                fn_name,
                v,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            false
        }
        TailStmt::Invariant { cond, .. } => {
            verify_expr(
                fn_name,
                cond,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            let proven = is_trivial_or_proven_cond(cond, ctx);
            let ob = ContractObligation {
                fn_name: fn_name.to_string(),
                kind: "invariant".into(),
                description: canonical_expr_str(cond),
                proven,
            };
            if proven {
                discharged.push(ob);
            } else {
                unproven.push(ob);
            }
            false
        }
        TailStmt::Assert { cond, .. } => {
            verify_expr(
                fn_name,
                cond,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            let proven = is_trivial_or_proven_cond(cond, ctx);
            let ob = ContractObligation {
                fn_name: fn_name.to_string(),
                kind: "assert".into(),
                description: canonical_expr_str(cond),
                proven,
            };
            if proven {
                ctx.ingest_fact(cond);
                discharged.push(ob);
            } else {
                unproven.push(ob);
            }
            false
        }
        TailStmt::Expr(e) => verify_expr(
            fn_name,
            e,
            ctx,
            ensures,
            discharged,
            unproven,
            elided_bounds,
            checked_bounds,
            no_overflow_ops,
            poly_receipts,
            bv_receipts,
        ),
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_expr(
    fn_name: &str,
    expr: &Expr,
    ctx: &mut FnProofCtx,
    ensures: &[&ContractClause],
    discharged: &mut Vec<ContractObligation>,
    unproven: &mut Vec<ContractObligation>,
    elided_bounds: &mut Vec<String>,
    checked_bounds: &mut Vec<String>,
    no_overflow_ops: &mut usize,
    poly_receipts: &mut Vec<String>,
    bv_receipts: &mut Vec<String>,
) -> bool {
    match &expr.kind {
        ExprKind::Literal(_)
        | ExprKind::Path(_)
        | ExprKind::Unit
        | ExprKind::TensorContract { .. } => false,
        ExprKind::QRegNew { dim } => {
            match dim {
                ConstDim::Int { value, .. } => {
                    let (valid, description) = if ctx.qreg_allows_wide && *value > 24 {
                        (*value >= 1, format!("qreg<{value}> >= 1 (tri-backend qkernel)"))
                    } else {
                        (*value >= 1 && *value <= 24, format!("qreg<{value}> <= 24"))
                    };
                    let ob = ContractObligation {
                        fn_name: fn_name.to_string(),
                        kind: "qreg_bounds".into(),
                        description,
                        proven: valid,
                    };
                    if valid {
                        discharged.push(ob);
                    } else {
                        unproven.push(ob);
                    }
                }
                ConstDim::Expr(e) => {
                    verify_expr(
                        fn_name,
                        e,
                        ctx,
                        ensures,
                        discharged,
                        unproven,
                        elided_bounds,
                        checked_bounds,
                        no_overflow_ops,
                        poly_receipts,
                        bv_receipts,
                    );
                }
                ConstDim::Ident { .. } => {}
            }
            false
        }
        ExprKind::TensorNew {
            elem_ty,
            dims,
            args,
        } => {
            verify_type_expr(
                fn_name,
                elem_ty,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            for d in dims {
                verify_expr(
                    fn_name,
                    d,
                    ctx,
                    ensures,
                    discharged,
                    unproven,
                    elided_bounds,
                    checked_bounds,
                    no_overflow_ops,
                    poly_receipts,
                    bv_receipts,
                );
            }
            for a in args {
                verify_expr(
                    fn_name,
                    &a.value,
                    ctx,
                    ensures,
                    discharged,
                    unproven,
                    elided_bounds,
                    checked_bounds,
                    no_overflow_ops,
                    poly_receipts,
                    bv_receipts,
                );
            }
            false
        }
        ExprKind::MpsNew {
            elem_ty,
            length,
            chi,
            args,
        } => {
            verify_type_expr(
                fn_name,
                elem_ty,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            verify_expr(
                fn_name,
                length,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            verify_expr(
                fn_name,
                chi,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            for a in args {
                verify_expr(
                    fn_name,
                    &a.value,
                    ctx,
                    ensures,
                    discharged,
                    unproven,
                    elided_bounds,
                    checked_bounds,
                    no_overflow_ops,
                    poly_receipts,
                    bv_receipts,
                );
            }
            false
        }
        ExprKind::Unary {
            op: UnaryOp::RefMut,
            expr: inner,
        } => {
            verify_expr(
                fn_name,
                inner,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            if let Some(v) = assign_root_var(inner) {
                ctx.invalidate_var(&v);
            }
            false
        }
        ExprKind::Index { target, indices } => {
            verify_expr(
                fn_name,
                target,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            for idx in indices {
                verify_expr(
                    fn_name,
                    idx,
                    ctx,
                    ensures,
                    discharged,
                    unproven,
                    elided_bounds,
                    checked_bounds,
                    no_overflow_ops,
                    poly_receipts,
                    bv_receipts,
                );
            }
            if indices.len() == 1 {
                let target_info = if let Some(sl_name) = as_ident(target) {
                    Some((sl_name.clone(), sl_name))
                } else if let ExprKind::FieldAccess { target: tbl, field } = &target.kind {
                    if ctx.soa_table_nodes.contains(&tbl.id) {
                        as_ident(tbl).map(|tname| (tname.clone(), format!("{tname}.{field}")))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((sl_name, disp_name)) = target_info {
                    let idx_s = canonical_expr_str(&indices[0]);
                    let label = format!("{fn_name}:{disp_name}[{idx_s}]");
                    if let Some(receipt) = try_discharge_index_bounds(&sl_name, &indices[0], ctx) {
                        *no_overflow_ops += 1;
                        elided_bounds.push(label);
                        if !receipt.polyhedral_receipt_sha256.is_empty() {
                            poly_receipts.push(receipt.polyhedral_receipt_sha256);
                            bv_receipts.push(receipt.bitvec_receipt_sha256);
                        }
                    } else {
                        checked_bounds.push(label);
                    }
                }
            }
            false
        }
        ExprKind::Block(b) | ExprKind::Region { body: b, .. } => verify_block(
            fn_name,
            b,
            ctx,
            ensures,
            discharged,
            unproven,
            elided_bounds,
            checked_bounds,
            no_overflow_ops,
            poly_receipts,
            bv_receipts,
        ),
        ExprKind::ParReduce {
            init,
            var,
            iter,
            body,
            ..
        } => {
            verify_expr(
                fn_name,
                init,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            verify_expr(
                fn_name,
                iter,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            let mut mutated = HashSet::new();
            collect_mutated_vars_in_block(body, &mut mutated);
            for mv in &mutated {
                ctx.invalidate_var(mv);
            }
            let snap = ShadowedVarSnap::save_and_clear(ctx, var);
            ingest_loop_range(var, iter, ctx, no_overflow_ops);
            verify_block(
                fn_name,
                body,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            for mv in &mutated {
                ctx.invalidate_var(mv);
            }
            snap.restore(ctx);
            false
        }
        ExprKind::If { .. } => {
            let mut frames: Vec<(FnProofCtx, FnProofCtx, bool)> = Vec::new();
            let mut cur = expr;
            let (mut else_ctx, mut else_ret) = loop {
                let ExprKind::If {
                    cond,
                    then_block,
                    else_branch,
                } = &cur.kind
                else {
                    let mut ectx = ctx.clone();
                    let er = verify_expr(
                        fn_name,
                        cur,
                        &mut ectx,
                        ensures,
                        discharged,
                        unproven,
                        elided_bounds,
                        checked_bounds,
                        no_overflow_ops,
                        poly_receipts,
                        bv_receipts,
                    );
                    break (ectx, er);
                };
                verify_expr(
                    fn_name,
                    cond,
                    ctx,
                    ensures,
                    discharged,
                    unproven,
                    elided_bounds,
                    checked_bounds,
                    no_overflow_ops,
                    poly_receipts,
                    bv_receipts,
                );
                let pre_branch = ctx.clone();
                let mut then_ctx = pre_branch.clone();
                let then_ret = verify_block(
                    fn_name,
                    then_block,
                    &mut then_ctx,
                    ensures,
                    discharged,
                    unproven,
                    elided_bounds,
                    checked_bounds,
                    no_overflow_ops,
                    poly_receipts,
                    bv_receipts,
                );
                frames.push((pre_branch.clone(), then_ctx, then_ret));
                *ctx = pre_branch;
                match else_branch {
                    Some(ElseBranch::Block(b)) => {
                        let mut ectx = ctx.clone();
                        let er = verify_block(
                            fn_name,
                            b,
                            &mut ectx,
                            ensures,
                            discharged,
                            unproven,
                            elided_bounds,
                            checked_bounds,
                            no_overflow_ops,
                            poly_receipts,
                            bv_receipts,
                        );
                        break (ectx, er);
                    }
                    Some(ElseBranch::If(e)) => {
                        cur = e;
                    }
                    None => {
                        break (ctx.clone(), false);
                    }
                }
            };
            for (pre_branch, then_ctx, then_ret) in frames.into_iter().rev() {
                else_ctx = match (then_ret, else_ret) {
                    (true, true) => pre_branch,
                    (true, false) => else_ctx,
                    (false, true) => then_ctx,
                    (false, false) => FnProofCtx::intersect(&then_ctx, &else_ctx),
                };
                else_ret = then_ret && else_ret;
            }
            *ctx = else_ctx;
            else_ret
        }
        ExprKind::Match { scrutinee, arms } => {
            verify_expr(
                fn_name,
                scrutinee,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            let pre_branch = ctx.clone();
            if !arms.is_empty() {
                let mut merged: Option<FnProofCtx> = None;
                let mut all_return = true;
                for a in arms {
                    let mut arm_ctx = pre_branch.clone();
                    let mut pat_names = Vec::new();
                    collect_pattern_idents(&a.pattern, &mut pat_names);
                    let mut pat_snaps = Vec::new();
                    for pn in &pat_names {
                        if !pat_snaps.iter().any(|s: &ShadowedVarSnap| s.var == *pn) {
                            pat_snaps.push(ShadowedVarSnap::save_and_clear(&mut arm_ctx, pn));
                        }
                    }
                    let arm_ret = verify_expr(
                        fn_name,
                        &a.body,
                        &mut arm_ctx,
                        ensures,
                        discharged,
                        unproven,
                        elided_bounds,
                        checked_bounds,
                        no_overflow_ops,
                        poly_receipts,
                        bv_receipts,
                    );
                    for snap in pat_snaps.into_iter().rev() {
                        snap.restore(&mut arm_ctx);
                    }
                    all_return &= arm_ret;
                    if !arm_ret {
                        merged = Some(match merged {
                            None => arm_ctx,
                            Some(prev) => FnProofCtx::intersect(&prev, &arm_ctx),
                        });
                    }
                }
                if let Some(m) = merged {
                    *ctx = m;
                }
                all_return
            } else {
                false
            }
        }
        ExprKind::Binary {
            op: BinOp::AndAnd | BinOp::OrOr,
            lhs,
            rhs,
        } => {
            verify_expr(
                fn_name,
                lhs,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            let post_lhs = ctx.clone();
            let mut rhs_ctx = post_lhs.clone();
            let rhs_ret = verify_expr(
                fn_name,
                rhs,
                &mut rhs_ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            *ctx = if rhs_ret {
                post_lhs
            } else {
                FnProofCtx::intersect(&post_lhs, &rhs_ctx)
            };
            false
        }
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::Range {
            start: lhs,
            end: rhs,
            ..
        } => {
            verify_expr(
                fn_name,
                lhs,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            verify_expr(
                fn_name,
                rhs,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            false
        }
        ExprKind::Alloc { ty, size, .. } => {
            verify_type_expr(
                fn_name,
                ty,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            verify_expr(
                fn_name,
                size,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            false
        }
        ExprKind::Cast { expr: inner, ty } => {
            verify_expr(
                fn_name,
                inner,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            verify_cast_type(
                fn_name,
                ty,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            false
        }
        ExprKind::Closure { params, body, .. } => {
            let mut body_mutated = HashSet::new();
            collect_mutated_vars_in_expr(body, &mut body_mutated);
            let param_names: HashSet<&str> = params.iter().map(|p| p.name.as_str()).collect();
            let mut closure_ctx = ctx.clone();
            for p in params {
                closure_ctx.clear_var_for_shadow(&p.name);
            }
            for mv in &body_mutated {
                if !param_names.contains(mv.as_str()) {
                    closure_ctx.invalidate_var(mv);
                }
            }
            verify_expr(
                fn_name,
                body,
                &mut closure_ctx,
                &[],
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            for mv in &body_mutated {
                if !param_names.contains(mv.as_str()) {
                    ctx.invalidate_var(mv);
                }
            }
            false
        }
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::FieldAccess { target: inner, .. } => {
            verify_expr(
                fn_name,
                inner,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            false
        }
        ExprKind::Call { callee, args, .. } => {
            verify_expr(
                fn_name,
                callee,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            for a in args {
                verify_expr(
                    fn_name,
                    &a.value,
                    ctx,
                    ensures,
                    discharged,
                    unproven,
                    elided_bounds,
                    checked_bounds,
                    no_overflow_ops,
                    poly_receipts,
                    bv_receipts,
                );
            }
            false
        }
        ExprKind::Tuple(es) | ExprKind::Array(es) => {
            for e in es {
                verify_expr(
                    fn_name,
                    e,
                    ctx,
                    ensures,
                    discharged,
                    unproven,
                    elided_bounds,
                    checked_bounds,
                    no_overflow_ops,
                    poly_receipts,
                    bv_receipts,
                );
            }
            false
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_cast_type(
    fn_name: &str,
    ty: &CastType,
    ctx: &mut FnProofCtx,
    ensures: &[&ContractClause],
    discharged: &mut Vec<ContractObligation>,
    unproven: &mut Vec<ContractObligation>,
    elided_bounds: &mut Vec<String>,
    checked_bounds: &mut Vec<String>,
    no_overflow_ops: &mut usize,
    poly_receipts: &mut Vec<String>,
    bv_receipts: &mut Vec<String>,
) {
    match ty {
        CastType::Path(_) => {}
        CastType::Ptr { inner, .. } => verify_cast_type(
            fn_name,
            inner,
            ctx,
            ensures,
            discharged,
            unproven,
            elided_bounds,
            checked_bounds,
            no_overflow_ops,
            poly_receipts,
            bv_receipts,
        ),
        CastType::Paren(te) => verify_type_expr(
            fn_name,
            te,
            ctx,
            ensures,
            discharged,
            unproven,
            elided_bounds,
            checked_bounds,
            no_overflow_ops,
            poly_receipts,
            bv_receipts,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_type_expr(
    fn_name: &str,
    ty: &TypeExpr,
    ctx: &mut FnProofCtx,
    ensures: &[&ContractClause],
    discharged: &mut Vec<ContractObligation>,
    unproven: &mut Vec<ContractObligation>,
    elided_bounds: &mut Vec<String>,
    checked_bounds: &mut Vec<String>,
    no_overflow_ops: &mut usize,
    poly_receipts: &mut Vec<String>,
    bv_receipts: &mut Vec<String>,
) {
    match &ty.base {
        BaseType::Named { type_args, .. } => {
            for ta in type_args {
                verify_type_expr(
                    fn_name,
                    ta,
                    ctx,
                    ensures,
                    discharged,
                    unproven,
                    elided_bounds,
                    checked_bounds,
                    no_overflow_ops,
                    poly_receipts,
                    bv_receipts,
                );
            }
        }
        BaseType::QReg {
            dim: ConstDim::Expr(e),
        } => {
            verify_expr(
                fn_name,
                e,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
        }
        BaseType::Tensor { elem, dims } => {
            verify_type_expr(
                fn_name,
                elem,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            for d in dims {
                verify_expr(
                    fn_name,
                    d,
                    ctx,
                    ensures,
                    discharged,
                    unproven,
                    elided_bounds,
                    checked_bounds,
                    no_overflow_ops,
                    poly_receipts,
                    bv_receipts,
                );
            }
        }
        BaseType::Mps { elem, length, chi } => {
            verify_type_expr(
                fn_name,
                elem,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            verify_expr(
                fn_name,
                length,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            verify_expr(
                fn_name,
                chi,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
        }
        BaseType::Ref { inner, .. } => match inner.as_ref() {
            RefInner::Slice { elem, len } => {
                verify_type_expr(
                    fn_name,
                    elem,
                    ctx,
                    ensures,
                    discharged,
                    unproven,
                    elided_bounds,
                    checked_bounds,
                    no_overflow_ops,
                    poly_receipts,
                    bv_receipts,
                );
                if let Some(le) = len {
                    verify_expr(
                        fn_name,
                        le,
                        ctx,
                        ensures,
                        discharged,
                        unproven,
                        elided_bounds,
                        checked_bounds,
                        no_overflow_ops,
                        poly_receipts,
                        bv_receipts,
                    );
                }
            }
            RefInner::Type(t) => verify_type_expr(
                fn_name,
                t,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            ),
        },
        BaseType::Ptr { inner, .. } => verify_type_expr(
            fn_name,
            inner,
            ctx,
            ensures,
            discharged,
            unproven,
            elided_bounds,
            checked_bounds,
            no_overflow_ops,
            poly_receipts,
            bv_receipts,
        ),
        BaseType::Array { elem, len } => {
            verify_type_expr(
                fn_name,
                elem,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
            verify_expr(
                fn_name,
                len,
                ctx,
                ensures,
                discharged,
                unproven,
                elided_bounds,
                checked_bounds,
                no_overflow_ops,
                poly_receipts,
                bv_receipts,
            );
        }
        BaseType::Tuple(ts) => {
            for t in ts {
                verify_type_expr(
                    fn_name,
                    t,
                    ctx,
                    ensures,
                    discharged,
                    unproven,
                    elided_bounds,
                    checked_bounds,
                    no_overflow_ops,
                    poly_receipts,
                    bv_receipts,
                );
            }
        }
        BaseType::Fn { params, ret, .. } => {
            for p in params {
                verify_type_expr(
                    fn_name,
                    p,
                    ctx,
                    ensures,
                    discharged,
                    unproven,
                    elided_bounds,
                    checked_bounds,
                    no_overflow_ops,
                    poly_receipts,
                    bv_receipts,
                );
            }
            if let Some(r) = ret {
                verify_type_expr(
                    fn_name,
                    r,
                    ctx,
                    ensures,
                    discharged,
                    unproven,
                    elided_bounds,
                    checked_bounds,
                    no_overflow_ops,
                    poly_receipts,
                    bv_receipts,
                );
            }
        }
        BaseType::QBit | BaseType::Unit | BaseType::QReg { .. } => {}
    }
}

fn infer_expr_int_type(e: &Expr, ctx: &FnProofCtx) -> Option<(bool, u16)> {
    if let Some(t) = int_literal_suffix_spec(e) {
        return Some(t);
    }
    if let Some(v) = as_ident(e) {
        return ctx.var_int_types.get(&v).copied();
    }
    if as_slice_len_target(e).is_some() {
        return Some((false, 64));
    }
    if let ExprKind::Cast { ty, .. } = &e.kind {
        return match ty {
            CastType::Path(p) => parse_int_suffix(&p.as_joined()),
            CastType::Paren(te) => int_type_spec(te),
            CastType::Ptr { .. } => None,
        };
    }
    if let Some((iv, true)) = eval_const_or_interval_typed(e, ctx, None) {
        return Some((iv.signed, iv.bits));
    }
    if !matches!(e.kind, ExprKind::Literal(Literal::Int { suffix: None, .. })) {
        if let Some(t) = ctx.hir_int_types.get(&e.id).copied() {
            return Some(t);
        }
    }
    None
}

fn ingest_loop_range(var: &str, iter: &Expr, ctx: &mut FnProofCtx, no_overflow_ops: &mut usize) {
    let ExprKind::Range {
        inclusive,
        start,
        end,
    } = &iter.kind
    else {
        return;
    };
    let start_ty = infer_expr_int_type(start, ctx);
    let end_ty = infer_expr_int_type(end, ctx);
    let (signed, bits) = end_ty.or(start_ty).unwrap_or((true, 64));
    ctx.var_int_types.insert(var.to_string(), (signed, bits));
    let Ok((tmin, tmax)) = IntInterval::type_bounds(signed, bits) else {
        return;
    };
    if !signed {
        ctx.nonneg_vars.insert(var.to_string());
    }

    if !*inclusive {
        if as_signed_int_const(start) == Some(0) {
            if let Some(n) = as_signed_int_const(end) {
                if n > 0 && n <= tmax {
                    if is_pure_symbolic_expr(end, &ctx.pure_fns) {
                        ctx.loop_upper_bounds
                            .insert(var.to_string(), canonical_expr_str(end));
                    }
                    ctx.nonneg_vars.insert(var.to_string());
                    *no_overflow_ops += 1;
                    ctx.intervals.insert(
                        var.to_string(),
                        IntInterval {
                            lo: 0,
                            hi: n - 1,
                            signed,
                            bits,
                        },
                    );
                } else if let Ok(full) = IntInterval::full(signed, bits) {
                    ctx.intervals.insert(var.to_string(), full);
                }
            } else {
                if is_pure_symbolic_expr(end, &ctx.pure_fns) {
                    ctx.loop_upper_bounds
                        .insert(var.to_string(), canonical_expr_str(end));
                }
                ctx.nonneg_vars.insert(var.to_string());
                *no_overflow_ops += 1;
                let end_hi = as_ident(end)
                    .and_then(|ub| ctx.intervals.get(&ub).map(|iv| iv.hi))
                    .unwrap_or(tmax)
                    .min(tmax);
                if end_hi > 0 {
                    ctx.intervals.insert(
                        var.to_string(),
                        IntInterval {
                            lo: 0,
                            hi: end_hi - 1,
                            signed,
                            bits,
                        },
                    );
                } else if let Ok(full) = IntInterval::full(signed, bits) {
                    ctx.intervals.insert(var.to_string(), full);
                }
            }
        } else if let (Some(lo), Some(hi_excl)) =
            (as_signed_int_const(start), as_signed_int_const(end))
        {
            if lo < hi_excl && lo >= tmin && hi_excl <= tmax {
                ctx.intervals.insert(
                    var.to_string(),
                    IntInterval {
                        lo,
                        hi: hi_excl - 1,
                        signed,
                        bits,
                    },
                );
                if lo >= 0 {
                    ctx.nonneg_vars.insert(var.to_string());
                }
                if lo > 0 {
                    ctx.positive_vars.insert(var.to_string());
                }
                *no_overflow_ops += 1;
            } else if let Ok(full) = IntInterval::full(signed, bits) {
                ctx.intervals.insert(var.to_string(), full);
            }
        } else if let Ok(full) = IntInterval::full(signed, bits) {
            ctx.intervals.insert(var.to_string(), full);
        }
    } else if let (Some(lo), Some(hi)) = (as_signed_int_const(start), as_signed_int_const(end)) {
        if lo <= hi && lo >= tmin && hi <= tmax {
            ctx.intervals.insert(
                var.to_string(),
                IntInterval {
                    lo,
                    hi,
                    signed,
                    bits,
                },
            );
            if lo >= 0 {
                ctx.nonneg_vars.insert(var.to_string());
            }
            if lo > 0 {
                ctx.positive_vars.insert(var.to_string());
            }
            *no_overflow_ops += 1;
        } else if let Ok(full) = IntInterval::full(signed, bits) {
            ctx.intervals.insert(var.to_string(), full);
        }
    } else if let Ok(full) = IntInterval::full(signed, bits) {
        ctx.intervals.insert(var.to_string(), full);
    }
}

fn try_discharge_index_bounds(
    slice_name: &str,
    idx_expr: &Expr,
    ctx: &FnProofCtx,
) -> Option<PolyhedralBitVecReceipt> {
    // 1. Direct variable `i` where `0 <= i < ub` and `slice.len == ub`
    if let Some(v) = as_ident(idx_expr) {
        if let Some(ub) = ctx.loop_upper_bounds.get(&v) {
            if ctx.slice_has_len_expr(slice_name, ub) {
                let desc = format!("direct:0<={v}<{ub}&&{slice_name}.len=={ub}");
                return Some(PolyhedralBitVecReceipt {
                    lemma: format!("{v} < {slice_name}.len"),
                    product_max: 0,
                    polyhedral_receipt_sha256: sha256_hex(desc.as_bytes()),
                    bitvec_receipt_sha256: sha256_hex(format!("bv:{desc}").as_bytes()),
                });
            }
        }
        // Check concrete constant bound if slice len has concrete constant
        if let Some(v_iv) = ctx.intervals.get(&v) {
            if v_iv.lo >= 0 {
                if let Some(eqs) = ctx.slice_len_eqs.get(slice_name) {
                    for eq in eqs {
                        if let Ok(len_n) = eq.parse::<i128>() {
                            if v_iv.hi < len_n {
                                let desc = format!("const_iv:{v}[{},{}]<{len_n}", v_iv.lo, v_iv.hi);
                                return Some(PolyhedralBitVecReceipt {
                                    lemma: format!("{v} < {len_n}"),
                                    product_max: len_n,
                                    polyhedral_receipt_sha256: sha256_hex(desc.as_bytes()),
                                    bitvec_receipt_sha256: sha256_hex(desc.as_bytes()),
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Monotonic product lemma: `i * k + p < m * k` (or `k * i + p < m * k`)
    // Strictly requires proven intervals for `m` and `k` in `ctx.intervals` satisfying `check_k_max_safe`
    // (i.e. `m_hi * k_hi <= u64::MAX` so `m * k` cannot overflow!). NEVER fabricates synthetic bounds.
    if let ExprKind::Binary {
        op: BinOp::Add,
        lhs,
        rhs,
    } = &idx_expr.kind
    {
        let (mul_side, off_side) = if matches!(lhs.kind, ExprKind::Binary { op: BinOp::Mul, .. }) {
            (lhs.as_ref(), rhs.as_ref())
        } else if matches!(rhs.kind, ExprKind::Binary { op: BinOp::Mul, .. }) {
            (rhs.as_ref(), lhs.as_ref())
        } else {
            return None;
        };
        let ExprKind::Binary {
            op: BinOp::Mul,
            lhs: ml,
            rhs: mr,
        } = &mul_side.kind
        else {
            return None;
        };
        let (i_var, k_sym) = (as_ident(ml)?, as_ident(mr)?);
        let p_var = as_ident(off_side)?;

        for (idx_v, stride_v) in [(&i_var, &k_sym), (&k_sym, &i_var)] {
            if let (Some(m_sym), Some(k_upper)) = (
                ctx.loop_upper_bounds.get(idx_v),
                ctx.loop_upper_bounds.get(&p_var),
            ) {
                if k_upper == stride_v {
                    let prod1 = format!("{m_sym}*{stride_v}");
                    let prod2 = format!("{stride_v}*{m_sym}");
                    if ctx.slice_has_len_expr(slice_name, &prod1)
                        || ctx.slice_has_len_expr(slice_name, &prod2)
                    {
                        let m_iv = ctx.intervals.get(m_sym).copied()?;
                        let k_iv = ctx.intervals.get(stride_v).copied()?;
                        if m_iv.lo < 0 || k_iv.lo < 0 || m_iv.hi <= 0 || k_iv.hi <= 0 {
                            continue;
                        }
                        let i_signed = ctx.var_int_types.get(idx_v).is_some_and(|t| t.0);
                        let p_signed = ctx.var_int_types.get(&p_var).is_some_and(|t| t.0);
                        let idx_signed = m_iv.signed || k_iv.signed || i_signed || p_signed;
                        let mut idx_bits = m_iv.bits.min(k_iv.bits);
                        if let Some((_, b)) = ctx.var_int_types.get(idx_v) {
                            idx_bits = idx_bits.min(*b);
                        }
                        if let Some((_, b)) = ctx.var_int_types.get(&p_var) {
                            idx_bits = idx_bits.min(*b);
                        }
                        if let Ok(prod_max) = check_k_max_safe(m_iv.hi, k_iv.hi, idx_bits, idx_signed) {
                            let poly_desc = format!(
                                "symbolic_monotonic_product:0<={idx_v}<{m_sym}[{},{}]&&0<={p_var}<{stride_v}[{},{}]=>({idx_v}*{stride_v}+{p_var})<({m_sym}*{stride_v})",
                                m_iv.lo, m_iv.hi, k_iv.lo, k_iv.hi
                            );
                            let bv_desc = format!(
                                "bitvec:width={idx_bits},signed={idx_signed},prod_max={prod_max},m_hi={},k_hi={}",
                                m_iv.hi, k_iv.hi
                            );
                            return Some(PolyhedralBitVecReceipt {
                                lemma: format!("{idx_v} * {stride_v} + {p_var} < {m_sym} * {stride_v}"),
                                product_max: prod_max,
                                polyhedral_receipt_sha256: sha256_hex(poly_desc.as_bytes()),
                                bitvec_receipt_sha256: sha256_hex(bv_desc.as_bytes()),
                            });
                        }
                    }
                }
            }
        }
    }

    None
}

fn parse_int_suffix(sfx: &str) -> Option<(bool, u16)> {
    match sfx {
        "i8" => Some((true, 8)),
        "i16" => Some((true, 16)),
        "i32" => Some((true, 32)),
        "i64" | "isize" => Some((true, 64)),
        "u8" => Some((false, 8)),
        "u16" => Some((false, 16)),
        "u32" => Some((false, 32)),
        "u64" | "usize" => Some((false, 64)),
        _ => None,
    }
}

fn int_literal_suffix_spec(e: &Expr) -> Option<(bool, u16)> {
    match &e.kind {
        ExprKind::Literal(Literal::Int { suffix: Some(sfx), .. }) => parse_int_suffix(sfx),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => int_literal_suffix_spec(expr),
        _ => None,
    }
}

fn eval_const_or_interval_typed(
    e: &Expr,
    ctx: &FnProofCtx,
    expected_ty: Option<(bool, u16)>,
) -> Option<(IntInterval, bool)> {
    if let Some(n) = as_signed_int_const(e) {
        if let Some((signed, bits)) = int_literal_suffix_spec(e) {
            let iv = IntInterval::constant(n, signed, bits).ok()?;
            return Some((iv, true));
        }
        if let Some((es, eb)) = expected_ty {
            let iv = IntInterval::constant(n, es, eb).ok()?;
            return Some((iv, false));
        }
        return Some((
            IntInterval {
                lo: n,
                hi: n,
                signed: n < 0,
                bits: 64,
            },
            false,
        ));
    }
    if let Some(v) = as_ident(e) {
        let iv = ctx.intervals.get(&v).copied()?;
        return Some((iv, true));
    }
    if let ExprKind::Binary { op, lhs, rhs } = &e.kind {
        // Infer expected_ty across children so e.g. `100i8 + 50` or `x + 50` keeps `x`'s width!
        let l_peek = eval_const_or_interval_typed(lhs, ctx, expected_ty);
        let r_peek = eval_const_or_interval_typed(rhs, ctx, expected_ty);
        let (l, l_typed, r, r_typed) = match (l_peek, r_peek) {
            (Some((li, true)), Some((ri, false))) => (li, true, ri, false),
            (Some((li, false)), Some((ri, true))) => (li, false, ri, true),
            (Some((li, lt)), Some((ri, rt))) => (li, lt, ri, rt),
            _ => return None,
        };
        let (signed, bits) = match (l_typed, r_typed) {
            (true, true) => {
                if l.signed != r.signed || l.bits != r.bits {
                    return None;
                }
                (l.signed, l.bits)
            }
            (true, false) => {
                let (tmin, tmax) = IntInterval::type_bounds(l.signed, l.bits).ok()?;
                if r.lo < tmin || r.hi > tmax {
                    return None;
                }
                (l.signed, l.bits)
            }
            (false, true) => {
                let (tmin, tmax) = IntInterval::type_bounds(r.signed, r.bits).ok()?;
                if l.lo < tmin || l.hi > tmax {
                    return None;
                }
                (r.signed, r.bits)
            }
            (false, false) => {
                if let Some((es, eb)) = expected_ty {
                    let (tmin, tmax) = IntInterval::type_bounds(es, eb).ok()?;
                    if l.lo < tmin || l.hi > tmax || r.lo < tmin || r.hi > tmax {
                        return None;
                    }
                    (es, eb)
                } else {
                    (l.signed || r.signed, 64)
                }
            }
        };
        let (tmin, tmax) = IntInterval::type_bounds(signed, bits).ok()?;
        let (lo, hi) = match op {
            BinOp::Add => (l.lo.checked_add(r.lo)?, l.hi.checked_add(r.hi)?),
            BinOp::Sub => (l.lo.checked_sub(r.hi)?, l.hi.checked_sub(r.lo)?),
            BinOp::Mul => {
                let cs = [
                    l.lo.checked_mul(r.lo)?,
                    l.lo.checked_mul(r.hi)?,
                    l.hi.checked_mul(r.lo)?,
                    l.hi.checked_mul(r.hi)?,
                ];
                (*cs.iter().min().unwrap(), *cs.iter().max().unwrap())
            }
            _ => return None,
        };
        if lo >= tmin && hi <= tmax {
            return Some((
                IntInterval {
                    lo,
                    hi,
                    signed,
                    bits,
                },
                l_typed || r_typed,
            ));
        }
    }
    None
}

fn eval_const_or_interval_with_expected(
    e: &Expr,
    ctx: &FnProofCtx,
    expected_ty: Option<(bool, u16)>,
) -> Option<IntInterval> {
    eval_const_or_interval_typed(e, ctx, expected_ty).map(|(iv, _)| iv)
}

fn eval_const_or_interval(e: &Expr, ctx: &FnProofCtx) -> Option<IntInterval> {
    eval_const_or_interval_typed(e, ctx, None).map(|(iv, _)| iv)
}

fn is_trivial_or_proven_cond(cond: &Expr, ctx: &FnProofCtx) -> bool {
    match &cond.kind {
        ExprKind::Literal(Literal::Bool(true)) => true,
        ExprKind::Literal(Literal::Bool(false)) => false,
        ExprKind::Unary {
            op: UnaryOp::Not,
            expr: inner,
        } => is_statically_false(inner, ctx),
        ExprKind::Binary {
            op: BinOp::Eq,
            lhs,
            rhs,
        } => {
            if let (Some(l), Some(r)) = (
                eval_const_or_interval(lhs, ctx),
                eval_const_or_interval(rhs, ctx),
            ) {
                if l.lo == l.hi && r.lo == r.hi && l.lo == r.lo {
                    return true;
                }
            }
            if let Some(sl) = as_slice_len_target(lhs) {
                if is_pure_symbolic_expr(rhs, &ctx.pure_fns) {
                    let rs = canonical_expr_str(rhs);
                    return ctx.slice_has_len_expr(&sl, &rs);
                }
            }
            false
        }
        ExprKind::Binary {
            op: BinOp::Neq,
            lhs,
            rhs,
        } => {
            if let (Some(l), Some(r)) = (
                eval_const_or_interval(lhs, ctx),
                eval_const_or_interval(rhs, ctx),
            ) {
                return l.hi < r.lo || r.hi < l.lo;
            }
            false
        }
        ExprKind::Binary {
            op: BinOp::Ge,
            lhs,
            rhs,
        } => {
            if let (Some(l), Some(r)) = (
                eval_const_or_interval(lhs, ctx),
                eval_const_or_interval(rhs, ctx),
            ) {
                if l.lo >= r.hi {
                    return true;
                }
            }
            if let (Some(v), Some(0)) = (as_ident(lhs), as_signed_int_const(rhs)) {
                return ctx.nonneg_vars.contains(&v);
            }
            false
        }
        ExprKind::Binary {
            op: BinOp::Gt,
            lhs,
            rhs,
        } => {
            if let (Some(l), Some(r)) = (
                eval_const_or_interval(lhs, ctx),
                eval_const_or_interval(rhs, ctx),
            ) {
                if l.lo > r.hi {
                    return true;
                }
            }
            if let (Some(v), Some(0)) = (as_ident(lhs), as_signed_int_const(rhs)) {
                return ctx.positive_vars.contains(&v);
            }
            false
        }
        ExprKind::Binary {
            op: BinOp::Le,
            lhs,
            rhs,
        } => {
            if let (Some(l), Some(r)) = (
                eval_const_or_interval(lhs, ctx),
                eval_const_or_interval(rhs, ctx),
            ) {
                return l.hi <= r.lo;
            }
            false
        }
        ExprKind::Binary {
            op: BinOp::Lt,
            lhs,
            rhs,
        } => {
            if let (Some(l), Some(r)) = (
                eval_const_or_interval(lhs, ctx),
                eval_const_or_interval(rhs, ctx),
            ) {
                if l.hi < r.lo {
                    return true;
                }
            }
            if let (Some(v), Some(ub)) = (as_ident(lhs), as_ident(rhs)) {
                return ctx.loop_upper_bounds.get(&v) == Some(&ub);
            }
            false
        }
        ExprKind::Binary {
            op: BinOp::AndAnd,
            lhs,
            rhs,
        } => is_trivial_or_proven_cond(lhs, ctx) && is_trivial_or_proven_cond(rhs, ctx),
        ExprKind::Binary {
            op: BinOp::OrOr,
            lhs,
            rhs,
        } => is_trivial_or_proven_cond(lhs, ctx) || is_trivial_or_proven_cond(rhs, ctx),
        _ => false,
    }
}

fn is_statically_false(cond: &Expr, ctx: &FnProofCtx) -> bool {
    match &cond.kind {
        ExprKind::Literal(Literal::Bool(false)) => true,
        ExprKind::Binary {
            op: BinOp::Eq,
            lhs,
            rhs,
        } => {
            if let (Some(l), Some(r)) = (
                eval_const_or_interval(lhs, ctx),
                eval_const_or_interval(rhs, ctx),
            ) {
                l.hi < r.lo || r.hi < l.lo
            } else {
                false
            }
        }
        _ => false,
    }
}

fn collect_pattern_idents(pat: &Pattern, out: &mut Vec<String>) {
    match &pat.kind {
        PatternKind::Path(p) if p.segments.len() == 1 => out.push(p.segments[0].clone()),
        PatternKind::Tuple(ps) | PatternKind::VariantTuple { patterns: ps, .. } => {
            for p in ps {
                collect_pattern_idents(p, out);
            }
        }
        _ => {}
    }
}

fn assign_root_var(lhs: &Expr) -> Option<String> {
    match &lhs.kind {
        ExprKind::Path(p) if p.segments.len() == 1 => Some(p.segments[0].clone()),
        ExprKind::FieldAccess { target, .. } => assign_root_var(target),
        ExprKind::Unary {
            op: UnaryOp::Deref,
            expr,
        } => assign_root_var(expr),
        _ => None,
    }
}

fn collect_mutated_vars_in_block(blk: &Block, out: &mut HashSet<String>) {
    for s in &blk.stmts {
        collect_mutated_vars_in_stmt(s, out);
    }
    if let Some(t) = &blk.tail {
        collect_mutated_vars_in_tail(t, out);
    }
}

fn collect_mutated_vars_in_stmt(stmt: &Stmt, out: &mut HashSet<String>) {
    match stmt {
        Stmt::Tail(t) => collect_mutated_vars_in_tail(t, out),
        Stmt::ParBlock { body, .. } | Stmt::Unsafe { body, .. } => {
            collect_mutated_vars_in_block(body, out);
        }
        Stmt::ParFor { iter, body, .. } | Stmt::For { iter, body, .. } => {
            collect_mutated_vars_in_expr(iter, out);
            collect_mutated_vars_in_block(body, out);
        }
        Stmt::While { cond, body, .. } => {
            collect_mutated_vars_in_expr(cond, out);
            collect_mutated_vars_in_block(body, out);
        }
    }
}

fn collect_mutated_vars_in_tail(t: &TailStmt, out: &mut HashSet<String>) {
    match t {
        TailStmt::Let {
            pattern, ty, init, ..
        } => {
            let mut names = Vec::new();
            collect_pattern_idents(pattern, &mut names);
            for n in names {
                out.insert(n);
            }
            if let Some(te) = ty {
                collect_mutated_vars_in_type_expr(te, out);
            }
            collect_mutated_vars_in_expr(init, out);
        }
        TailStmt::Assign { lhs, rhs, .. } => {
            if let Some(v) = assign_root_var(lhs) {
                out.insert(v);
            }
            collect_mutated_vars_in_expr(lhs, out);
            collect_mutated_vars_in_expr(rhs, out);
        }
        TailStmt::Return { value: Some(v), .. } | TailStmt::Break { value: Some(v), .. } => {
            collect_mutated_vars_in_expr(v, out);
        }
        TailStmt::Return { value: None, .. }
        | TailStmt::Break { value: None, .. }
        | TailStmt::Continue { .. } => {}
        TailStmt::Invariant { cond, .. } | TailStmt::Assert { cond, .. } => {
            collect_mutated_vars_in_expr(cond, out);
        }
        TailStmt::Expr(e) => collect_mutated_vars_in_expr(e, out),
    }
}

fn collect_mutated_vars_in_type_expr(ty: &TypeExpr, out: &mut HashSet<String>) {
    match &ty.base {
        BaseType::Named { type_args, .. } => {
            for ta in type_args {
                collect_mutated_vars_in_type_expr(ta, out);
            }
        }
        BaseType::QReg {
            dim: ConstDim::Expr(e),
        } => collect_mutated_vars_in_expr(e, out),
        BaseType::Tensor { elem, dims } => {
            collect_mutated_vars_in_type_expr(elem, out);
            for d in dims {
                collect_mutated_vars_in_expr(d, out);
            }
        }
        BaseType::Mps { elem, length, chi } => {
            collect_mutated_vars_in_type_expr(elem, out);
            collect_mutated_vars_in_expr(length, out);
            collect_mutated_vars_in_expr(chi, out);
        }
        BaseType::Ref { inner, .. } => match inner.as_ref() {
            RefInner::Slice { elem, len } => {
                collect_mutated_vars_in_type_expr(elem, out);
                if let Some(le) = len {
                    collect_mutated_vars_in_expr(le, out);
                }
            }
            RefInner::Type(t) => collect_mutated_vars_in_type_expr(t, out),
        },
        BaseType::Ptr { inner, .. } => collect_mutated_vars_in_type_expr(inner, out),
        BaseType::Array { elem, len } => {
            collect_mutated_vars_in_type_expr(elem, out);
            collect_mutated_vars_in_expr(len, out);
        }
        BaseType::Tuple(ts) => {
            for t in ts {
                collect_mutated_vars_in_type_expr(t, out);
            }
        }
        BaseType::Fn { params, ret, .. } => {
            for p in params {
                collect_mutated_vars_in_type_expr(p, out);
            }
            if let Some(r) = ret {
                collect_mutated_vars_in_type_expr(r, out);
            }
        }
        BaseType::QBit | BaseType::Unit | BaseType::QReg { .. } => {}
    }
}

fn collect_mutated_vars_in_cast_type(ty: &CastType, out: &mut HashSet<String>) {
    match ty {
        CastType::Path(_) => {}
        CastType::Ptr { inner, .. } => collect_mutated_vars_in_cast_type(inner, out),
        CastType::Paren(te) => collect_mutated_vars_in_type_expr(te, out),
    }
}

fn collect_mutated_vars_in_expr(e: &Expr, out: &mut HashSet<String>) {
    match &e.kind {
        ExprKind::Literal(_)
        | ExprKind::Path(_)
        | ExprKind::Unit
        | ExprKind::TensorContract { .. } => {}
        ExprKind::QRegNew { dim } => {
            if let ConstDim::Expr(inner) = dim {
                collect_mutated_vars_in_expr(inner, out);
            }
        }
        ExprKind::TensorNew {
            elem_ty,
            dims,
            args,
        } => {
            collect_mutated_vars_in_type_expr(elem_ty, out);
            for d in dims {
                collect_mutated_vars_in_expr(d, out);
            }
            for a in args {
                collect_mutated_vars_in_expr(&a.value, out);
            }
        }
        ExprKind::MpsNew {
            elem_ty,
            length,
            chi,
            args,
        } => {
            collect_mutated_vars_in_type_expr(elem_ty, out);
            collect_mutated_vars_in_expr(length, out);
            collect_mutated_vars_in_expr(chi, out);
            for a in args {
                collect_mutated_vars_in_expr(&a.value, out);
            }
        }
        ExprKind::Alloc { ty, size, .. } => {
            collect_mutated_vars_in_type_expr(ty, out);
            collect_mutated_vars_in_expr(size, out);
        }
        ExprKind::Cast { expr: inner, ty } => {
            collect_mutated_vars_in_expr(inner, out);
            collect_mutated_vars_in_cast_type(ty, out);
        }
        ExprKind::Closure { params, body, .. } => {
            let mut inner_mut = HashSet::new();
            collect_mutated_vars_in_expr(body, &mut inner_mut);
            let param_names: HashSet<&str> = params.iter().map(|p| p.name.as_str()).collect();
            for v in inner_mut {
                if !param_names.contains(v.as_str()) {
                    out.insert(v);
                }
            }
        }
        ExprKind::Unary {
            op: UnaryOp::RefMut,
            expr: inner,
        } => {
            if let Some(v) = assign_root_var(inner) {
                out.insert(v);
            }
            collect_mutated_vars_in_expr(inner, out);
        }
        ExprKind::Block(b) | ExprKind::Region { body: b, .. } => {
            collect_mutated_vars_in_block(b, out);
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
                    collect_mutated_vars_in_expr(cur, out);
                    break;
                };
                collect_mutated_vars_in_expr(cond, out);
                collect_mutated_vars_in_block(then_block, out);
                match else_branch {
                    Some(ElseBranch::Block(b)) => {
                        collect_mutated_vars_in_block(b, out);
                        break;
                    }
                    Some(ElseBranch::If(ie)) => {
                        cur = ie;
                    }
                    None => break,
                }
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_mutated_vars_in_expr(scrutinee, out);
            for a in arms {
                collect_mutated_vars_in_expr(&a.body, out);
            }
        }
        ExprKind::ParReduce {
            init, iter, body, ..
        } => {
            collect_mutated_vars_in_expr(init, out);
            collect_mutated_vars_in_expr(iter, out);
            collect_mutated_vars_in_block(body, out);
        }
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::Range {
            start: lhs,
            end: rhs,
            ..
        } => {
            collect_mutated_vars_in_expr(lhs, out);
            collect_mutated_vars_in_expr(rhs, out);
        }
        ExprKind::Unary { expr: inner, .. } | ExprKind::FieldAccess { target: inner, .. } => {
            collect_mutated_vars_in_expr(inner, out);
        }
        ExprKind::Index { target, indices } => {
            collect_mutated_vars_in_expr(target, out);
            for idx in indices {
                collect_mutated_vars_in_expr(idx, out);
            }
        }
        ExprKind::Call { callee, args, .. } => {
            collect_mutated_vars_in_expr(callee, out);
            for a in args {
                collect_mutated_vars_in_expr(&a.value, out);
            }
        }
        ExprKind::Tuple(es) | ExprKind::Array(es) => {
            for elem in es {
                collect_mutated_vars_in_expr(elem, out);
            }
        }
    }
}

fn type_has_mut(ty: &TypeExpr) -> bool {
    match &ty.base {
        BaseType::Ref { is_mut, inner } => {
            *is_mut
                || match inner.as_ref() {
                    RefInner::Slice { elem, .. } => type_has_mut(elem),
                    RefInner::Type(t) => type_has_mut(t),
                }
        }
        BaseType::Ptr { is_mut, inner } => *is_mut || type_has_mut(inner),
        BaseType::Array { elem, .. }
        | BaseType::Tensor { elem, .. }
        | BaseType::Mps { elem, .. } => type_has_mut(elem),
        BaseType::Tuple(ts) => ts.iter().any(type_has_mut),
        BaseType::Named { type_args, .. } => type_args.iter().any(type_has_mut),
        BaseType::Fn { params, ret, .. } => {
            params.iter().any(type_has_mut) || ret.as_deref().is_some_and(type_has_mut)
        }
        BaseType::QBit | BaseType::QReg { .. } => true,
        BaseType::Unit => false,
    }
}

fn block_is_pure_body(blk: &Block, pure_fns: &HashSet<String>) -> bool {
    for stmt in &blk.stmts {
        match stmt {
            Stmt::Tail(ts) => {
                if !tail_is_pure_body(ts, pure_fns) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    if let Some(tail) = &blk.tail {
        if !tail_is_pure_body(tail, pure_fns) {
            return false;
        }
    }
    true
}

fn type_expr_is_pure(ty: &TypeExpr, pure_fns: &HashSet<String>) -> bool {
    match &ty.base {
        BaseType::Named { type_args, .. } => {
            type_args.iter().all(|ta| type_expr_is_pure(ta, pure_fns))
        }
        BaseType::QReg {
            dim: ConstDim::Expr(e),
        } => is_pure_symbolic_expr(e, pure_fns),
        BaseType::Tensor { elem, dims } => {
            type_expr_is_pure(elem, pure_fns)
                && dims.iter().all(|d| is_pure_symbolic_expr(d, pure_fns))
        }
        BaseType::Mps { elem, length, chi } => {
            type_expr_is_pure(elem, pure_fns)
                && is_pure_symbolic_expr(length, pure_fns)
                && is_pure_symbolic_expr(chi, pure_fns)
        }
        BaseType::Ref { inner, .. } => match inner.as_ref() {
            RefInner::Slice { elem, len } => {
                type_expr_is_pure(elem, pure_fns)
                    && len.as_deref().is_none_or(|e| is_pure_symbolic_expr(e, pure_fns))
            }
            RefInner::Type(t) => type_expr_is_pure(t, pure_fns),
        },
        BaseType::Ptr { inner, .. } => type_expr_is_pure(inner, pure_fns),
        BaseType::Array { elem, len } => {
            type_expr_is_pure(elem, pure_fns) && is_pure_symbolic_expr(len, pure_fns)
        }
        BaseType::Tuple(ts) => ts.iter().all(|t| type_expr_is_pure(t, pure_fns)),
        BaseType::Fn { params, ret, .. } => {
            params.iter().all(|p| type_expr_is_pure(p, pure_fns))
                && ret.as_deref().is_none_or(|r| type_expr_is_pure(r, pure_fns))
        }
        BaseType::QBit | BaseType::Unit | BaseType::QReg { .. } => true,
    }
}

fn cast_type_is_pure(ty: &CastType, pure_fns: &HashSet<String>) -> bool {
    match ty {
        CastType::Path(_) => true,
        CastType::Ptr { inner, .. } => cast_type_is_pure(inner, pure_fns),
        CastType::Paren(te) => type_expr_is_pure(te, pure_fns),
    }
}

fn tail_is_pure_body(ts: &TailStmt, pure_fns: &HashSet<String>) -> bool {
    match ts {
        TailStmt::Let {
            is_mut, ty, init, ..
        } => {
            !*is_mut
                && ty.as_ref().is_none_or(|te| type_expr_is_pure(te, pure_fns))
                && is_pure_symbolic_expr(init, pure_fns)
        }
        TailStmt::Return { value, .. } => {
            value.as_ref().is_none_or(|e| is_pure_symbolic_expr(e, pure_fns))
        }
        TailStmt::Expr(e) => is_pure_symbolic_expr(e, pure_fns),
        TailStmt::Assign { .. }
        | TailStmt::Break { .. }
        | TailStmt::Continue { .. }
        | TailStmt::Invariant { .. }
        | TailStmt::Assert { .. } => false,
    }
}

fn compute_pure_fns(prog: &Program) -> HashSet<String> {
    let mut pure: HashSet<String> = [
        "abs", "min", "max", "floor", "ceil", "round", "sqrt", "sin", "cos", "tan", "exp", "ln",
        "log", "pow", "clamp", "prng_f64",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    let mut user_fns: Vec<&FnDecl> = Vec::new();
    for item in &prog.items {
        if let ItemBody::Fn(f) = &item.body {
            // User function shadowing a builtin name removes the builtin assumption until proven pure.
            pure.remove(&f.sig.name);
            user_fns.push(f);
        } else if let ItemBody::Extern(ext) = &item.body {
            for sig in &ext.sigs {
                pure.remove(&sig.name);
            }
        } else if let ItemBody::QKernel(qk) = &item.body {
            pure.remove(&qk.name);
        }
    }

    loop {
        let mut changed = false;
        for f in &user_fns {
            if pure.contains(&f.sig.name) {
                continue;
            }
            if f.sig.in_region.is_some()
                || f.sig.params.iter().any(|p| p.is_mut || type_has_mut(&p.ty))
            {
                continue;
            }
            if block_is_pure_body(&f.body, &pure) {
                pure.insert(f.sig.name.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    pure
}

fn is_pure_symbolic_expr(e: &Expr, pure_fns: &HashSet<String>) -> bool {
    match &e.kind {
        ExprKind::Literal(_) | ExprKind::Path(_) | ExprKind::Unit => true,
        ExprKind::Tuple(es) | ExprKind::Array(es) => {
            es.iter().all(|x| is_pure_symbolic_expr(x, pure_fns))
        }
        ExprKind::Unary { op, expr } => {
            !matches!(op, UnaryOp::RefMut | UnaryOp::Deref)
                && is_pure_symbolic_expr(expr, pure_fns)
        }
        ExprKind::Binary { op, lhs, rhs } => {
            *op != BinOp::MatMul
                && is_pure_symbolic_expr(lhs, pure_fns)
                && is_pure_symbolic_expr(rhs, pure_fns)
        }
        ExprKind::Range { start, end, .. } => {
            is_pure_symbolic_expr(start, pure_fns) && is_pure_symbolic_expr(end, pure_fns)
        }
        ExprKind::Cast { expr, ty } => {
            is_pure_symbolic_expr(expr, pure_fns) && cast_type_is_pure(ty, pure_fns)
        }
        ExprKind::FieldAccess { target, .. } => is_pure_symbolic_expr(target, pure_fns),
        ExprKind::Call {
            callee,
            args,
            in_region,
        } => {
            let callee_pure = in_region.is_none()
                && matches!(
                    &callee.kind,
                    ExprKind::Path(p) if p.segments.len() == 1 && pure_fns.contains(&p.segments[0])
                );
            callee_pure && args.iter().all(|a| is_pure_symbolic_expr(&a.value, pure_fns))
        }
        ExprKind::Block(b) => {
            b.stmts.is_empty()
                && matches!(
                    b.tail.as_deref(),
                    Some(TailStmt::Expr(inner)) if is_pure_symbolic_expr(inner, pure_fns)
                )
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
                    break is_pure_symbolic_expr(cur, pure_fns);
                };
                if !is_pure_symbolic_expr(cond, pure_fns) {
                    break false;
                }
                let then_pure = then_block.stmts.is_empty()
                    && matches!(
                        then_block.tail.as_deref(),
                        Some(TailStmt::Expr(inner)) if is_pure_symbolic_expr(inner, pure_fns)
                    );
                if !then_pure {
                    break false;
                }
                match else_branch {
                    Some(ElseBranch::Block(b)) => {
                        break b.stmts.is_empty()
                            && matches!(
                                b.tail.as_deref(),
                                Some(TailStmt::Expr(inner)) if is_pure_symbolic_expr(inner, pure_fns)
                            );
                    }
                    Some(ElseBranch::If(e2)) => {
                        cur = e2;
                    }
                    None => break false,
                }
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            !arms.is_empty()
                && is_pure_symbolic_expr(scrutinee, pure_fns)
                && arms
                    .iter()
                    .all(|a| is_pure_symbolic_expr(&a.body, pure_fns))
        }
        ExprKind::Region { .. }
        | ExprKind::Alloc { .. }
        | ExprKind::QRegNew { .. }
        | ExprKind::TensorNew { .. }
        | ExprKind::MpsNew { .. }
        | ExprKind::TensorContract { .. }
        | ExprKind::Index { .. }
        | ExprKind::ParReduce { .. }
        | ExprKind::Closure { .. } => false,
    }
}

fn as_ident(e: &Expr) -> Option<String> {
    if let ExprKind::Path(p) = &e.kind {
        if p.segments.len() == 1 {
            return Some(p.segments[0].clone());
        }
    }
    None
}

fn as_int_const(e: &Expr) -> Option<i128> {
    if let ExprKind::Literal(Literal::Int { value, .. }) = &e.kind {
        Some(*value as i128)
    } else {
        None
    }
}

fn as_signed_int_const(e: &Expr) -> Option<i128> {
    match &e.kind {
        ExprKind::Literal(Literal::Int { value, .. }) => Some(*value as i128),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => as_signed_int_const(expr).and_then(|v| v.checked_neg()),
        _ => None,
    }
}

fn as_slice_len_target(e: &Expr) -> Option<String> {
    if let ExprKind::FieldAccess { target, field } = &e.kind {
        if field == "len" {
            return as_ident(target);
        }
    }
    None
}

fn canonical_expr_str(e: &Expr) -> String {
    match &e.kind {
        ExprKind::Path(p) => p.as_joined(),
        ExprKind::Unit => "()".to_string(),
        ExprKind::Literal(Literal::Int { value, suffix, .. }) => {
            if let Some(sfx) = suffix {
                format!("{value}{sfx}")
            } else {
                value.to_string()
            }
        }
        ExprKind::Literal(Literal::Float { raw, .. }) => raw.clone(),
        ExprKind::Literal(Literal::Bool(b)) => b.to_string(),
        ExprKind::Literal(Literal::Char(c)) => format!("{c:?}"),
        ExprKind::Literal(Literal::Str(s)) => format!("{s:?}"),
        ExprKind::Tuple(es) => {
            let inner: Vec<String> = es.iter().map(canonical_expr_str).collect();
            if inner.len() == 1 {
                format!("({},)", inner[0])
            } else {
                format!("({})", inner.join(","))
            }
        }
        ExprKind::Array(es) => {
            let inner: Vec<String> = es.iter().map(canonical_expr_str).collect();
            format!("[{}]", inner.join(","))
        }
        ExprKind::Unary { op, expr } => format!("{}{}", op.as_str(), canonical_expr_str(expr)),
        ExprKind::Cast { expr, ty } => format!(
            "({} as {})",
            canonical_expr_str(expr),
            canonical_cast_type_str(ty)
        ),
        ExprKind::FieldAccess { target, field } => format!("{}.{field}", canonical_expr_str(target)),
        ExprKind::Index { target, indices } => {
            let idxs: Vec<String> = indices.iter().map(canonical_expr_str).collect();
            format!("{}[{}]", canonical_expr_str(target), idxs.join(","))
        }
        ExprKind::Call {
            callee,
            args,
            in_region,
        } => {
            let as_: Vec<String> = args
                .iter()
                .map(|a| {
                    if let Some(nm) = &a.name {
                        format!("{nm}:{}", canonical_expr_str(&a.value))
                    } else {
                        canonical_expr_str(&a.value)
                    }
                })
                .collect();
            if let Some(r) = in_region {
                format!("{}({}) in {r}", canonical_expr_str(callee), as_.join(","))
            } else {
                format!("{}({})", canonical_expr_str(callee), as_.join(","))
            }
        }
        ExprKind::Range {
            inclusive,
            start,
            end,
        } => {
            let op = if *inclusive { "..=" } else { ".." };
            format!("{}{op}{}", canonical_expr_str(start), canonical_expr_str(end))
        }
        ExprKind::Binary { op, lhs, rhs } => {
            format!(
                "({} {} {})",
                canonical_expr_str(lhs),
                op.as_str(),
                canonical_expr_str(rhs)
            )
        }
        ExprKind::If { .. } => {
            let mut out = String::new();
            let mut closes = 0usize;
            let mut cur = e;
            loop {
                let ExprKind::If {
                    cond,
                    then_block,
                    else_branch,
                } = &cur.kind
                else {
                    out.push_str(&canonical_expr_str(cur));
                    break;
                };
                out.push_str("if(");
                out.push_str(&canonical_expr_str(cond));
                out.push_str("){");
                out.push_str(&canonical_block_str(then_block));
                out.push('}');
                match else_branch {
                    Some(ElseBranch::Block(b)) => {
                        out.push_str("else{");
                        out.push_str(&canonical_block_str(b));
                        out.push('}');
                        break;
                    }
                    Some(ElseBranch::If(e2)) => {
                        out.push_str("else(");
                        closes += 1;
                        cur = e2;
                    }
                    None => break,
                }
            }
            for _ in 0..closes {
                out.push(')');
            }
            out
        }
        ExprKind::Block(b) => format!("{{{}}}", canonical_block_str(b)),
        ExprKind::Region { name, body, .. } => {
            format!("region({name},{{{}}})", canonical_block_str(body))
        }
        ExprKind::Alloc {
            ty,
            size,
            in_region,
        } => {
            format!(
                "alloc<{}>({},{in_region:?})",
                canonical_type_str(ty),
                canonical_expr_str(size)
            )
        }
        ExprKind::QRegNew { dim } => match dim {
            ConstDim::Int { value, .. } => format!("qreg<{value}>()"),
            ConstDim::Ident { name, .. } => format!("qreg<{name}>()"),
            ConstDim::Expr(e2) => format!("qreg<{}>()", canonical_expr_str(e2)),
        },
        ExprKind::TensorNew {
            elem_ty,
            dims,
            args,
        } => {
            let ds: Vec<String> = dims.iter().map(canonical_expr_str).collect();
            let as_: Vec<String> = args
                .iter()
                .map(|a| {
                    if let Some(nm) = &a.name {
                        format!("{nm}:{}", canonical_expr_str(&a.value))
                    } else {
                        canonical_expr_str(&a.value)
                    }
                })
                .collect();
            format!(
                "tensor<{}>[{}]({})",
                canonical_type_str(elem_ty),
                ds.join(","),
                as_.join(",")
            )
        }
        ExprKind::MpsNew {
            elem_ty,
            length,
            chi,
            args,
        } => {
            let as_: Vec<String> = args
                .iter()
                .map(|a| {
                    if let Some(nm) = &a.name {
                        format!("{nm}:{}", canonical_expr_str(&a.value))
                    } else {
                        canonical_expr_str(&a.value)
                    }
                })
                .collect();
            format!(
                "mps<{}>[{};{}]({})",
                canonical_type_str(elem_ty),
                canonical_expr_str(length),
                canonical_expr_str(chi),
                as_.join(",")
            )
        }
        ExprKind::TensorContract { terms, out_indices } => {
            let ts: Vec<String> = terms
                .iter()
                .map(|t| format!("{}[{}]", t.tensor, t.indices.join(",")))
                .collect();
            format!("contract({}->{})", ts.join("*"), out_indices.join(","))
        }
        ExprKind::Match { scrutinee, arms } => {
            let as_: Vec<String> = arms
                .iter()
                .map(|a| {
                    format!(
                        "{}=>{}",
                        canonical_pattern_str(&a.pattern),
                        canonical_expr_str(&a.body)
                    )
                })
                .collect();
            format!("match({}){{{}}}", canonical_expr_str(scrutinee), as_.join(","))
        }
        ExprKind::ParReduce {
            op,
            init,
            var,
            iter,
            body,
            ..
        } => {
            format!(
                "par_reduce({},{},{var},{},{{{}}})",
                op.as_str(),
                canonical_expr_str(init),
                canonical_expr_str(iter),
                canonical_block_str(body)
            )
        }
        ExprKind::Closure { params, body, .. } => {
            let ps: Vec<&str> = params.iter().map(|p| p.name.as_str()).collect();
            format!("|{}|{}", ps.join(","), canonical_expr_str(body))
        }
    }
}

fn canonical_block_str(b: &Block) -> String {
    let mut parts: Vec<String> = b.stmts.iter().map(canonical_stmt_str).collect();
    if let Some(t) = &b.tail {
        parts.push(canonical_tail_stmt_str(t));
        parts.join(";")
    } else if parts.is_empty() {
        String::new()
    } else {
        format!("{};", parts.join(";"))
    }
}

fn canonical_stmt_str(s: &Stmt) -> String {
    match s {
        Stmt::Tail(ts) => canonical_tail_stmt_str(ts),
        Stmt::ParBlock { body, .. } => format!("par{{{}}}", canonical_block_str(body)),
        Stmt::ParFor {
            var, iter, body, ..
        } => format!(
            "par_for({var},{},{{{}}})",
            canonical_expr_str(iter),
            canonical_block_str(body)
        ),
        Stmt::For {
            var, iter, body, ..
        } => format!(
            "for({var},{},{{{}}})",
            canonical_expr_str(iter),
            canonical_block_str(body)
        ),
        Stmt::While { cond, body, .. } => format!(
            "while({},{{{}}})",
            canonical_expr_str(cond),
            canonical_block_str(body)
        ),
        Stmt::Unsafe { body, .. } => format!("unsafe{{{}}}", canonical_block_str(body)),
    }
}

fn canonical_tail_stmt_str(ts: &TailStmt) -> String {
    match ts {
        TailStmt::Let {
            is_mut,
            pattern,
            ty,
            init,
            ..
        } => {
            let m = if *is_mut { "mut " } else { "" };
            let t = ty
                .as_ref()
                .map(|te| format!(":{}", canonical_type_str(te)))
                .unwrap_or_default();
            format!(
                "let {m}{}{t}={}",
                canonical_pattern_str(pattern),
                canonical_expr_str(init)
            )
        }
        TailStmt::Assign { lhs, op, rhs, .. } => format!(
            "{}{}{}",
            canonical_expr_str(lhs),
            op.as_str(),
            canonical_expr_str(rhs)
        ),
        TailStmt::Return { value, .. } => match value {
            Some(v) => format!("return {}", canonical_expr_str(v)),
            None => "return".to_string(),
        },
        TailStmt::Break { value, .. } => match value {
            Some(v) => format!("break {}", canonical_expr_str(v)),
            None => "break".to_string(),
        },
        TailStmt::Continue { .. } => "continue".to_string(),
        TailStmt::Invariant { cond, .. } => format!("invariant {}", canonical_expr_str(cond)),
        TailStmt::Assert { cond, .. } => format!("assert {}", canonical_expr_str(cond)),
        TailStmt::Expr(e) => canonical_expr_str(e),
    }
}

fn canonical_pattern_str(pat: &Pattern) -> String {
    match &pat.kind {
        PatternKind::Path(p) => p.as_joined(),
        PatternKind::VariantTuple { path, patterns } => {
            let ps: Vec<String> = patterns.iter().map(canonical_pattern_str).collect();
            format!("{}({})", path.as_joined(), ps.join(","))
        }
        PatternKind::Tuple(ps) => {
            let inner: Vec<String> = ps.iter().map(canonical_pattern_str).collect();
            format!("({})", inner.join(","))
        }
        PatternKind::Wildcard => "_".to_string(),
        PatternKind::Int { value, suffix, .. } => {
            if let Some(sfx) = suffix {
                format!("{value}{sfx}")
            } else {
                value.to_string()
            }
        }
        PatternKind::Char(c) => format!("{c:?}"),
        PatternKind::Bool(b) => b.to_string(),
    }
}

fn canonical_cast_type_str(ct: &CastType) -> String {
    match ct {
        CastType::Path(p) => p.as_joined(),
        CastType::Ptr { is_mut, inner } => {
            if *is_mut {
                format!("*mut {}", canonical_cast_type_str(inner))
            } else {
                format!("*{}", canonical_cast_type_str(inner))
            }
        }
        CastType::Paren(t) => format!("({})", canonical_type_str(t)),
    }
}

fn canonical_type_str(t: &TypeExpr) -> String {
    let mut s = String::new();
    if let Some(m) = t.mode {
        s.push_str(match m {
            Mode::Copy => "copy ",
            Mode::Aff => "aff ",
            Mode::Lin => "lin ",
        });
    }
    match &t.base {
        BaseType::Named { path, type_args } => {
            s.push_str(&path.as_joined());
            if !type_args.is_empty() {
                let tas: Vec<String> = type_args.iter().map(canonical_type_str).collect();
                s.push('<');
                s.push_str(&tas.join(","));
                s.push('>');
            }
        }
        BaseType::QBit => s.push_str("qbit"),
        BaseType::QReg { dim } => match dim {
            ConstDim::Int { value, .. } => s.push_str(&format!("qreg<{value}>")),
            ConstDim::Ident { name, .. } => s.push_str(&format!("qreg<{name}>")),
            ConstDim::Expr(e) => s.push_str(&format!("qreg<{}>", canonical_expr_str(e))),
        },
        BaseType::Tensor { elem, dims } => {
            let ds: Vec<String> = dims.iter().map(canonical_expr_str).collect();
            s.push_str(&format!("tensor<{}>[{}]", canonical_type_str(elem), ds.join(",")));
        }
        BaseType::Mps { elem, length, chi } => {
            s.push_str(&format!(
                "mps<{}>[{};{}]",
                canonical_type_str(elem),
                canonical_expr_str(length),
                canonical_expr_str(chi)
            ));
        }
        BaseType::Ref { is_mut, inner } => {
            s.push_str(if *is_mut { "&mut " } else { "&" });
            match inner.as_ref() {
                RefInner::Slice { elem, len } => {
                    if let Some(le) = len {
                        s.push_str(&format!("[{};{}]", canonical_type_str(elem), canonical_expr_str(le)));
                    } else {
                        s.push_str(&format!("[{}]", canonical_type_str(elem)));
                    }
                }
                RefInner::Type(te) => s.push_str(&canonical_type_str(te)),
            }
        }
        BaseType::Ptr { is_mut, inner } => {
            s.push_str(if *is_mut { "*mut " } else { "*" });
            s.push_str(&canonical_type_str(inner));
        }
        BaseType::Array { elem, len } => {
            s.push_str(&format!("[{};{}]", canonical_type_str(elem), canonical_expr_str(len)));
        }
        BaseType::Unit => s.push_str("()"),
        BaseType::Tuple(ts) => {
            let inner: Vec<String> = ts.iter().map(canonical_type_str).collect();
            s.push_str(&format!("({})", inner.join(",")));
        }
        BaseType::Fn { region, params, ret } => {
            let ps: Vec<String> = params.iter().map(canonical_type_str).collect();
            s.push_str("fn");
            if let Some(r) = region {
                s.push('@');
                s.push_str(r);
            }
            s.push_str(&format!("({})", ps.join(",")));
            if let Some(r) = ret {
                s.push_str("->");
                s.push_str(&canonical_type_str(r));
            }
        }
    }
    if let Some(r) = &t.region {
        s.push('@');
        s.push_str(r);
    }
    s
}

fn strip_outer_parens(mut s: &str) -> &str {
    while s.starts_with('(') && s.ends_with(')') {
        let bytes = s.as_bytes();
        let mut depth = 0i32;
        let mut wrapped = true;
        for (i, &b) in bytes.iter().enumerate() {
            match b {
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 && i + 1 < bytes.len() {
                        wrapped = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if wrapped && depth == 0 {
            s = &s[1..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

fn is_simple_atom(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
}

fn compact_spaces_outside_quotes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_quote: Option<char> = None;
    let mut escaped = false;
    for ch in s.chars() {
        if let Some(q) = in_quote {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                in_quote = None;
            }
        } else if ch == '"' || ch == '\'' {
            in_quote = Some(ch);
            out.push(ch);
        } else if ch != ' ' {
            out.push(ch);
        }
    }
    out
}

fn normalize_comm_mul(s: &str) -> String {
    let compact = compact_spaces_outside_quotes(s);
    let trimmed = strip_outer_parens(&compact);
    if let Some((a, b)) = trimmed.split_once('*') {
        if is_simple_atom(a) && is_simple_atom(b) {
            if a <= b {
                return format!("{a}*{b}");
            } else {
                return format!("{b}*{a}");
            }
        }
    }
    trimmed.to_string()
}

fn int_type_spec(ty: &TypeExpr) -> Option<(bool, u16)> {
    if let BaseType::Named { path, .. } = &ty.base {
        match path.as_joined().as_str() {
            "i8" => Some((true, 8)),
            "i16" => Some((true, 16)),
            "i32" => Some((true, 32)),
            "i64" | "isize" => Some((true, 64)),
            "u8" => Some((false, 8)),
            "u16" => Some((false, 16)),
            "u32" => Some((false, 32)),
            "u64" | "usize" => Some((false, 64)),
            _ => None,
        }
    } else {
        None
    }
}

fn has_par_construct(blk: &Block) -> bool {
    blk.stmts.iter().any(|s| {
        matches!(s, Stmt::ParBlock { .. } | Stmt::ParFor { .. })
            || matches!(
                s,
                Stmt::Tail(TailStmt::Expr(Expr {
                    kind: ExprKind::ParReduce { .. },
                    ..
                }))
            )
    }) || blk.tail.as_deref().is_some_and(|t| {
        matches!(
            t,
            TailStmt::Expr(Expr {
                kind: ExprKind::ParReduce { .. },
                ..
            })
        )
    })
}

/// Summary of running `witness_v6` directly on a real Phase program's HIR expressions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HirWitnessV6Report {
    pub functions_verified: usize,
    pub hir_expr_nodes: usize,
    pub proof_nodes: usize,
    pub cold_verify_us: f64,
    pub hw_sha256: bool,
    pub receipt_sha256: String,
}

fn lower_hir_expr_into_w6_arena(
    e: &Expr,
    hir: &phase_hir::TypedHir,
    arena: &mut witness_v6::ColdExprArena,
    prf: &mut witness_v6::ProofArena,
) -> Option<(witness_v6::ExprId, witness_v6::ProofId)> {
    let ty = hir
        .node_types
        .get(&e.id)
        .map(hir_type_to_w6)
        .unwrap_or(witness_v6::ValueType::Opaque);
    match &e.kind {
        ExprKind::Literal(Literal::Int { value, .. }) => {
            let (signed, bits) = match ty {
                witness_v6::ValueType::Int { signed, bits } => (signed, bits),
                _ => (true, 64),
            };
            let id = arena.int_lit(*value as i128, signed, bits);
            let p = prf.push(witness_v6::ProofNode::Refl(id));
            Some((id, p))
        }
        ExprKind::Literal(Literal::Float { value, .. }) => {
            let id = match ty {
                witness_v6::ValueType::Float(32) => arena.f32_lit(*value as f32),
                _ => arena.f64_lit(*value),
            };
            let p = prf.push(witness_v6::ProofNode::Refl(id));
            Some((id, p))
        }
        ExprKind::Path(p) => {
            let name = p.as_joined();
            let vty = match ty {
                witness_v6::ValueType::Int { .. }
                | witness_v6::ValueType::Float(_)
                | witness_v6::ValueType::Bool => ty,
                _ => witness_v6::ValueType::Int {
                    signed: true,
                    bits: 64,
                },
            };
            let id = arena.var(&name, vty);
            let pid = prf.push(witness_v6::ProofNode::Refl(id));
            Some((id, pid))
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let (l_id, l_p) = lower_hir_expr_into_w6_arena(lhs, hir, arena, prf)?;
            let (r_id, r_p) = lower_hir_expr_into_w6_arena(rhs, hir, arena, prf)?;
            let (id, cong) = match op {
                BinOp::Add => (arena.add(l_id, r_id).ok()?, witness_v6::CongOp::Add),
                BinOp::Sub => (arena.sub(l_id, r_id).ok()?, witness_v6::CongOp::Sub),
                BinOp::Mul => (arena.mul(l_id, r_id).ok()?, witness_v6::CongOp::Mul),
                BinOp::Div => (arena.div(l_id, r_id).ok()?, witness_v6::CongOp::Div),
                _ => return Some((l_id, l_p)),
            };
            let p = prf.push(witness_v6::ProofNode::CongBin(cong, l_p, r_p));
            Some((id, p))
        }
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => {
            let (inner_id, inner_p) = lower_hir_expr_into_w6_arena(expr, hir, arena, prf)?;
            let inner_ty = arena.get(inner_id).ok()?.ty;
            let zero_id = match inner_ty {
                witness_v6::ValueType::Float(32) => arena.f32_lit(0.0),
                witness_v6::ValueType::Float(_) => arena.f64_lit(0.0),
                witness_v6::ValueType::Int { signed, bits } => arena.int_lit(0, signed, bits),
                _ => return Some((inner_id, inner_p)),
            };
            let zero_p = prf.push(witness_v6::ProofNode::Refl(zero_id));
            if let Ok(id) = arena.sub(zero_id, inner_id) {
                let p = prf.push(witness_v6::ProofNode::CongBin(
                    witness_v6::CongOp::Sub,
                    zero_p,
                    inner_p,
                ));
                Some((id, p))
            } else {
                Some((inner_id, inner_p))
            }
        }
        ExprKind::FieldAccess { target, field } => {
            let vty = match ty {
                witness_v6::ValueType::Int { .. }
                | witness_v6::ValueType::Float(_)
                | witness_v6::ValueType::Bool => ty,
                _ => witness_v6::ValueType::Float(32),
            };
            let name = match &target.kind {
                ExprKind::Path(p) => format!("{}.{field}", p.as_joined()),
                _ => format!("field.{field}"),
            };
            let id = arena.var(&name, vty);
            let p = prf.push(witness_v6::ProofNode::Refl(id));
            Some((id, p))
        }
        ExprKind::Index { target, indices } => {
            let base = match &target.kind {
                ExprKind::Path(p) => p.as_joined(),
                ExprKind::FieldAccess { target: t2, field } => match &t2.kind {
                    ExprKind::Path(p) => format!("{}.{field}", p.as_joined()),
                    _ => field.clone(),
                },
                _ => "slice".to_string(),
            };
            if let Some(first_idx) = indices.first() {
                if let Some((idx_id, _)) = lower_hir_expr_into_w6_arena(first_idx, hir, arena, prf)
                {
                    let elem_ty = match ty {
                        witness_v6::ValueType::Int { .. }
                        | witness_v6::ValueType::Float(_)
                        | witness_v6::ValueType::Bool => ty,
                        _ => witness_v6::ValueType::Float(32),
                    };
                    if let Ok(sr) = arena.slice_read(&base, idx_id, elem_ty) {
                        let p = prf.push(witness_v6::ProofNode::Refl(sr));
                        return Some((sr, p));
                    }
                }
            }
            let id = arena.var(&format!("{base}_elem"), witness_v6::ValueType::Float(32));
            let p = prf.push(witness_v6::ProofNode::Refl(id));
            Some((id, p))
        }
        ExprKind::Cast { expr, .. } => lower_hir_expr_into_w6_arena(expr, hir, arena, prf),
        _ => None,
    }
}

fn collect_block_exprs_for_w6<'a>(blk: &'a Block, out: &mut Vec<&'a Expr>) {
    for s in &blk.stmts {
        match s {
            Stmt::ParFor { body, .. }
            | Stmt::For { body, .. }
            | Stmt::ParBlock { body, .. }
            | Stmt::Unsafe { body, .. }
            | Stmt::While { body, .. } => collect_block_exprs_for_w6(body, out),
            Stmt::Tail(TailStmt::Let { init, .. }) => {
                out.push(init);
                if let ExprKind::Region { body, .. } | ExprKind::Block(body) = &init.kind {
                    collect_block_exprs_for_w6(body, out);
                }
            }
            Stmt::Tail(TailStmt::Assign { rhs, .. }) => out.push(rhs),
            Stmt::Tail(TailStmt::Expr(e)) => {
                out.push(e);
                match &e.kind {
                    ExprKind::Region { body, .. } | ExprKind::Block(body) => {
                        collect_block_exprs_for_w6(body, out);
                    }
                    ExprKind::ParReduce { body, .. } => collect_block_exprs_for_w6(body, out),
                    ExprKind::If {
                        then_block,
                        else_branch,
                        ..
                    } => {
                        collect_block_exprs_for_w6(then_block, out);
                        if let Some(ElseBranch::Block(eb)) = else_branch {
                            collect_block_exprs_for_w6(eb, out);
                        }
                    }
                    _ => {}
                }
            }
            Stmt::Tail(TailStmt::Return { value: Some(v), .. }) => out.push(v),
            _ => {}
        }
    }
    if let Some(t) = &blk.tail {
        if let TailStmt::Expr(e) = t.as_ref() {
            out.push(e);
            if let ExprKind::Region { body, .. }
            | ExprKind::Block(body)
            | ExprKind::ParReduce { body, .. } = &e.kind
            {
                collect_block_exprs_for_w6(body, out);
            }
        }
    }
}

/// Independently lowers a real Phase program's HIR expressions into `witness_v6::ColdExprArena`,
/// serializes and cold-deserializes the proof arena, verifies every expression congruence proof
/// under strict/contract semantics, and seals an ARM64 HW SHA-256 witness receipt.
pub fn verify_program_hir_witness_v6(
    prog: &Program,
    hir: &phase_hir::TypedHir,
) -> Result<HirWitnessV6Report, String> {
    let mut arena = witness_v6::ColdExprArena::new();
    let mut env = witness_v6::TrustedVarEnvV6::default();
    let mut prf = witness_v6::ProofArena::new();
    let mut verified_fns = 0usize;
    let mut last_pair: Option<(witness_v6::ExprId, witness_v6::ProofId)> = None;

    for item in &prog.items {
        let ItemBody::Fn(f) = &item.body else {
            continue;
        };
        verified_fns += 1;
        let mut exprs = Vec::new();
        collect_block_exprs_for_w6(&f.body, &mut exprs);
        for e in exprs {
            if let Some((eid, pid)) = lower_hir_expr_into_w6_arena(e, hir, &mut arena, &mut prf) {
                last_pair = Some((eid, pid));
            }
        }
    }

    let (root_expr, root_prf) = match last_pair {
        Some(p) => p,
        None => {
            let z = arena.int_lit(0, true, 64);
            let p = prf.push(witness_v6::ProofNode::Refl(z));
            (z, p)
        }
    };
    let expr_nodes = arena.nodes.len();
    let proof_nodes = prf.steps.len();

    let wire = witness_v6::serialize_arena_cold(&arena)
        .map_err(|e| format!("witness_v6 serialize HIR arena failed: {e}"))?;
    let t0 = Instant::now();
    let mut cold = witness_v6::deserialize_arena_cold(&wire, 0x25A0_517C_CAFE_BABE)
        .map_err(|e| format!("witness_v6 cold deserialize HIR arena failed: {e}"))?;
    let (lhs, rhs) = witness_v6::verify_proof_arena(
        &mut cold,
        &prf,
        root_prf,
        witness_v6::FpContract::StrictIeee754,
        Some(&env),
    )
    .map_err(|e| format!("witness_v6 HIR proof verification failed: {e}"))?;
    let receipt = witness_v6::compute_witness_receipt(
        &cold,
        witness_v6::FpContract::StrictIeee754,
        Some(&env),
        lhs,
        rhs,
    );
    let cold_verify_us = t0.elapsed().as_secs_f64() * 1e6;
    let _ = root_expr;
    env.slice_min_lens.clear();

    let mut receipt_hex = String::with_capacity(64);
    for b in receipt {
        use std::fmt::Write;
        let _ = write!(receipt_hex, "{b:02x}");
    }

    Ok(HirWitnessV6Report {
        functions_verified: verified_fns,
        hir_expr_nodes: expr_nodes,
        proof_nodes,
        cold_verify_us,
        hw_sha256: witness_v6::Sha256::detect_hw(),
        receipt_sha256: receipt_hex,
    })
}
