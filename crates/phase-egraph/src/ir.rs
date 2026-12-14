use phase_ast::{NodeId, ReduceOp};
use phase_hir::{HirType, effect};
use serde::{Deserialize, Serialize};

use crate::cost::HwRegime;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Default)]
pub struct EClassId(pub u32);

impl EClassId {
    #[inline]
    pub fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl From<usize> for EClassId {
    #[inline]
    fn from(value: usize) -> Self {
        Self(value as u32)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EffectMask(pub u16);

impl Default for EffectMask {
    fn default() -> Self {
        Self::PURE_MASK
    }
}

impl EffectMask {
    pub const PURE_MASK: Self = Self(effect::PURE);
    pub const MEM_READ_MASK: Self = Self(effect::MEM_READ);
    pub const MEM_WRITE_MASK: Self = Self(effect::MEM_WRITE);
    pub const REGION_ALLOC_MASK: Self = Self(effect::REGION_ALLOC);
    pub const PARALLEL_FORK_MASK: Self = Self(effect::PARALLEL_FORK);
    pub const QUANTUM_UNITARY_MASK: Self = Self(effect::QUANTUM_UNITARY);
    pub const QUANTUM_MEASURE_MASK: Self = Self(effect::QUANTUM_MEASURE);
    pub const FFI_CALL_MASK: Self = Self(effect::FFI_CALL);
    pub const UNSAFE_OP_MASK: Self = Self(effect::UNSAFE_OP);
    pub const TENSOR_AD_MASK: Self = Self(effect::TENSOR_AD);
    pub const MAY_TRAP: u16 = 0x0400;
    pub const MAY_TRAP_MASK: Self = Self(Self::MAY_TRAP);

    pub const BARRIER_BITS: u16 = effect::MEM_WRITE
        | effect::PARALLEL_FORK
        | effect::QUANTUM_UNITARY
        | effect::QUANTUM_MEASURE
        | effect::FFI_CALL
        | effect::UNSAFE_OP;

    #[inline]
    pub const fn from_raw(bits: u16) -> Self {
        if bits == 0 {
            Self(effect::PURE)
        } else {
            Self(bits)
        }
    }

    #[inline]
    pub const fn bits(self) -> u16 {
        self.0
    }

    #[inline]
    pub const fn is_pure(self) -> bool {
        (self.0 & !effect::PURE) == 0
    }

    #[inline]
    pub const fn is_barrier(self) -> bool {
        (self.0 & Self::BARRIER_BITS) != 0
    }

    #[inline]
    pub const fn may_trap(self) -> bool {
        (self.0 & Self::MAY_TRAP) != 0
    }

    #[inline]
    pub const fn is_reorderable_pure(self) -> bool {
        (self.0
            & (Self::BARRIER_BITS
                | effect::MEM_READ
                | effect::REGION_ALLOC
                | effect::TENSOR_AD
                | Self::MAY_TRAP))
            == 0
    }

    #[inline]
    pub const fn has(self, flag: u16) -> bool {
        (self.0 & flag) != 0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ValueType {
    Int { signed: bool, bits: u16 },
    Float(u16),
    Bool,
    Tensor { elem_bits: u16, is_float: bool, rank: usize },
    Unit,
    Opaque,
}

impl ValueType {
    pub fn from_hir(ty: &HirType) -> Self {
        match ty {
            HirType::Int(bits) => ValueType::Int {
                signed: true,
                bits: *bits,
            },
            HirType::UInt(bits) => ValueType::Int {
                signed: false,
                bits: *bits,
            },
            HirType::Float(bits) => ValueType::Float(*bits),
            HirType::Bool => ValueType::Bool,
            HirType::Unit => ValueType::Unit,
            HirType::Tensor { elem, rank, .. } => {
                let (elem_bits, is_float) = match elem.as_ref() {
                    HirType::Float(b) => (*b, true),
                    HirType::Int(b) | HirType::UInt(b) => (*b, false),
                    _ => (64, true),
                };
                ValueType::Tensor {
                    elem_bits,
                    is_float,
                    rank: *rank,
                }
            }
            _ => ValueType::Opaque,
        }
    }

    #[inline]
    pub const fn is_integer(self) -> bool {
        matches!(self, ValueType::Int { .. })
    }

    #[inline]
    pub const fn is_unsigned_int(self) -> bool {
        matches!(self, ValueType::Int { signed: false, .. })
    }

    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, ValueType::Float(_))
    }

    #[inline]
    pub const fn int_bits(self) -> Option<u16> {
        match self {
            ValueType::Int { bits, .. } => Some(bits),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReduceKind {
    Add,
    Mul,
    BitAnd,
    BitOr,
    BitXor,
    Custom(String),
}

impl From<&ReduceOp> for ReduceKind {
    fn from(op: &ReduceOp) -> Self {
        match op {
            ReduceOp::Add => Self::Add,
            ReduceOp::Mul => Self::Mul,
            ReduceOp::BitAnd => Self::BitAnd,
            ReduceOp::BitOr => Self::BitOr,
            ReduceOp::BitXor => Self::BitXor,
            ReduceOp::Ident(s) => Self::Custom(s.clone()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PhaseOp {
    ConstInt { value: i128, signed: bool, bits: u16 },
    ConstFloat { bits: u64, width: u16 },
    ConstBool(bool),
    Var(String),
    Opaque(String),

    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Neg,
    Shl,
    Shr,
    Rotl,
    Rotr,
    BitAnd,
    BitOr,
    BitXor,
    Fma,
    Fms,
    Fnma,
    Relu,

    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Not,
    Select,

    MatMul,
    BiasAdd,
    BiasRelu,
    FusedMatMulBiasRelu,
    Contract { out_indices: Vec<String> },

    ParReduce { op: ReduceKind, fast_math: bool },
    ParFor { tile: Option<(u32, u32)>, gpu_hint: bool, simd_hint: bool },
    LoopNest { tile: Option<(u32, u32)>, parallel: bool },

    SoaLoad { field: String },
    SoaStore { field: String },

    Barrier { effect_mask: u16, label: String },
    EffectNode { effect_mask: u16, op: String },
    Call { name: String },
    RootList,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ENode {
    pub op: PhaseOp,
    pub children: Vec<EClassId>,
    pub ty: ValueType,
    pub effect_mask: EffectMask,
    pub fast_math: bool,
    pub in_par_reduce: bool,
    pub hir_node: Option<NodeId>,
    pub tile_hint: Option<(u32, u32)>,
    pub shape_hint: Option<(usize, usize, usize)>,
    pub cost_override: Option<u64>,
    #[serde(default)]
    pub regime_override: Option<HwRegime>,
    #[serde(default)]
    pub mem_epoch: u64,
}

impl ENode {
    pub fn new(op: PhaseOp, children: Vec<EClassId>, ty: ValueType) -> Self {
        let effect_mask = match &op {
            PhaseOp::Div | PhaseOp::Rem => EffectMask::MAY_TRAP_MASK,
            PhaseOp::SoaLoad { .. } => {
                EffectMask::from_raw(effect::MEM_READ | EffectMask::MAY_TRAP)
            }
            PhaseOp::SoaStore { .. } => {
                EffectMask::from_raw(effect::MEM_WRITE | EffectMask::MAY_TRAP)
            }
            _ => EffectMask::PURE_MASK,
        };
        Self {
            op,
            children,
            ty,
            effect_mask,
            fast_math: false,
            in_par_reduce: false,
            hir_node: None,
            tile_hint: None,
            shape_hint: None,
            cost_override: None,
            regime_override: None,
            mem_epoch: 0,
        }
    }

    pub fn synthetic(op_cost: u64, children: Vec<EClassId>) -> Self {
        Self {
            op: PhaseOp::Opaque("synthetic".to_string()),
            children,
            ty: ValueType::Opaque,
            effect_mask: EffectMask::PURE_MASK,
            fast_math: false,
            in_par_reduce: false,
            hir_node: None,
            tile_hint: None,
            shape_hint: None,
            cost_override: Some(op_cost),
            regime_override: None,
            mem_epoch: 0,
        }
    }

    pub fn synthetic_with_regime(
        op_cost: u64,
        children: Vec<EClassId>,
        regime: HwRegime,
    ) -> Self {
        Self::synthetic(op_cost, children).with_regime(regime)
    }

    pub fn with_regime(mut self, regime: HwRegime) -> Self {
        self.regime_override = Some(regime);
        self
    }

    pub fn with_effect(mut self, mask: EffectMask) -> Self {
        self.effect_mask = mask;
        self
    }

    pub fn with_fast_math(mut self, fast_math: bool) -> Self {
        self.fast_math = fast_math;
        self
    }

    pub fn with_par_reduce(mut self, in_par_reduce: bool) -> Self {
        self.in_par_reduce = in_par_reduce;
        self
    }

    pub fn with_hir_node(mut self, id: NodeId) -> Self {
        self.hir_node = Some(id);
        self
    }

    pub fn with_tile_hint(mut self, tile: Option<(u32, u32)>) -> Self {
        self.tile_hint = tile;
        self
    }

    pub fn with_shape_hint(mut self, shape: Option<(usize, usize, usize)>) -> Self {
        self.shape_hint = shape;
        self
    }

    pub fn canonical_key(&self, mut find: impl FnMut(EClassId) -> EClassId) -> ENodeKey {
        let canonical_children = self.children.iter().map(|&c| find(c)).collect();
        ENodeKey {
            op: self.op.clone(),
            children: canonical_children,
            ty: self.ty,
            effect_mask: self.effect_mask,
            fast_math: self.fast_math,
            in_par_reduce: self.in_par_reduce,
            tile_hint: self.tile_hint,
            shape_hint: self.shape_hint,
            cost_override: self.cost_override,
            regime_override: self.regime_override,
            mem_epoch: self.mem_epoch,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ENodeKey {
    pub op: PhaseOp,
    pub children: Vec<EClassId>,
    pub ty: ValueType,
    pub effect_mask: EffectMask,
    pub fast_math: bool,
    pub in_par_reduce: bool,
    pub tile_hint: Option<(u32, u32)>,
    pub shape_hint: Option<(usize, usize, usize)>,
    pub cost_override: Option<u64>,
    pub regime_override: Option<HwRegime>,
    pub mem_epoch: u64,
}

/// Encode an `f64` constant into width-exact IEEE-754 bits (16, 32, or 64) aligned with
/// `phase-agent::verify::validate_const_float_bits` and `witness_v6`.
pub fn encode_const_float_bits(val: f64, width: u16) -> u64 {
    match width {
        16 => {
            let b64 = val.to_bits();
            let sign = ((b64 >> 63) & 1) as u16;
            let exp64 = ((b64 >> 52) & 0x7FF) as i32;
            let mant64 = b64 & 0x000F_FFFF_FFFF_FFFF;
            let b16 = if exp64 == 0x7FF {
                if mant64 == 0 {
                    (sign << 15) | 0x7C00
                } else {
                    let payload = ((mant64 >> 42) as u16) & 0x03FF;
                    (sign << 15) | 0x7C00 | payload.max(1)
                }
            } else {
                let exp = exp64 - 1023;
                if exp > 15 {
                    (sign << 15) | 0x7C00
                } else if exp < -24 {
                    sign << 15
                } else if exp < -14 {
                    let full_mant = (1u64 << 52) | mant64;
                    let shift = (-14 - exp) + 42;
                    let round_bit = 1u64 << (shift - 1);
                    let sticky = (full_mant & (round_bit - 1)) != 0;
                    let mut mant16 = (full_mant >> shift) as u16;
                    let half = (full_mant & round_bit) != 0;
                    if half && (sticky || (mant16 & 1) != 0) {
                        mant16 += 1;
                    }
                    (sign << 15) | mant16
                } else {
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
                                return ((sign << 15) | 0x7C00) as u64;
                            }
                        }
                    }
                    (sign << 15) | (res_exp << 10) | (res_mant & 0x03FF)
                }
            };
            b16 as u64
        }
        32 => (val as f32).to_bits() as u64,
        _ => val.to_bits(),
    }
}

/// Decode width-exact IEEE-754 bits (16, 32, or 64) back to `f64`.
pub fn decode_const_float_bits(bits: u64, width: u16) -> f64 {
    match width {
        16 => {
            let b16 = bits as u16;
            let sign = ((b16 >> 15) & 1) as u64;
            let exp = ((b16 >> 10) & 0x1F) as i32;
            let mant = (b16 & 0x03FF) as u64;
            if exp == 0 {
                if mant == 0 {
                    return f64::from_bits(sign << 63);
                }
                let mut m = mant;
                let mut e = -14i32;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                let f64_exp = ((e + 1023) as u64) << 52;
                let f64_mant = (m & 0x03FF) << 42;
                f64::from_bits((sign << 63) | f64_exp | f64_mant)
            } else if exp == 31 {
                if mant == 0 {
                    f64::from_bits((sign << 63) | (0x7FFu64 << 52))
                } else {
                    f64::from_bits((sign << 63) | (0x7FFu64 << 52) | (1u64 << 51) | (mant << 42))
                }
            } else {
                let f64_exp = (((exp - 15) + 1023) as u64) << 52;
                let f64_mant = mant << 42;
                f64::from_bits((sign << 63) | f64_exp | f64_mant)
            }
        }
        32 => f32::from_bits(bits as u32) as f64,
        _ => f64::from_bits(bits),
    }
}
