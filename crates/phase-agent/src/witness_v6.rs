// ============================================================================
// Phase v2.3 Hardened Proof-Carrying Witness Verifier (`proof_witness_v6`)
//
// Promoted directly into `phase_agent::verify::witness_v6`:
//   - [PW5-EFFECT-1] Strict `PURE`-only reorderability/erasability (excludes raw `MEM_READ`).
//   - [PW5-EFFECT-2] Rejects empty `0x0000`, unknown high bits, and contradictory `PURE | <other>`.
//   - [PW5-RECEIPT]  Canonically commits `TrustedVarEnv` (BTree-ordered, length-prefixed,
//                    domain-separated) into streaming ARM64 HW SHA-256 receipts.
//   - [PW5-COLD-OPT] Sub-350us cold deserialized 7,023-node integer DAG verification via
//                    32B `ArenaExpr`, L1-resident open-addressed 8-bit FP `intern_slots` &
//                    `sym_slots`, fused single-pass cold rebuild + O(N) PW4-1 bijection proof,
//                    and zero-allocation streaming ARM64 HW SHA-256.
//   - [PW6-DEAD-BUG] Eliminated dead unmasked `validate_warm_intern`; every slot index masks
//                    the 8-bit fingerprint via `slot & 0x00FF_FFFF`.
//   - [PW6-WIRE-HARDEN] Bounded `Vec::with_capacity` against remaining wire bytes & hard cap,
//                    checked slice arithmetic, strict `0|1` bool tags, full `ExprOp` wire
//                    coverage, and strict trailing-byte rejection.
// ============================================================================

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hint::black_box;

use phase_ast::NodeId;
use phase_egraph::ExecutionTarget;

// ----------------------------------------------------------------------------
// 1. Zero-Allocation 4KB-Buffered Streaming ARM64 HW SHA-256 + SW Fallback
// ----------------------------------------------------------------------------
const SHA_BUF_CAP: usize = 4096;
const MAX_ARENA_ITEMS: usize = 0x00FF_FFFE; // < 16M so (idx + 1) fits in 24-bit slot index

pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; SHA_BUF_CAP],
    len: usize,
    total_bytes: u64,
    hw: bool,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    const H0: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    #[inline]
    pub fn detect_hw() -> bool {
        #[cfg(target_arch = "aarch64")]
        {
            std::arch::is_aarch64_feature_detected!("sha2")
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            false
        }
    }

    #[inline]
    pub fn new() -> Self {
        Self {
            h: Self::H0,
            buf: [0u8; SHA_BUF_CAP],
            len: 0,
            total_bytes: 0,
            hw: Self::detect_hw(),
        }
    }

    #[inline]
    pub fn new_sw_only() -> Self {
        Self {
            h: Self::H0,
            buf: [0u8; SHA_BUF_CAP],
            len: 0,
            total_bytes: 0,
            hw: false,
        }
    }

    #[inline]
    pub fn new_domain(domain_tag: &[u8]) -> Self {
        let mut s = Self::new();
        s.update_bytes_lp(domain_tag);
        s
    }

    pub fn digest(data: &[u8]) -> [u8; 32] {
        let mut s = Self::new();
        s.update(data);
        s.finalize()
    }

    fn compress_blocks_sw(state: &mut [u32; 8], data: &[u8]) {
        for chunk in data.chunks_exact(64) {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes([
                    chunk[4 * i],
                    chunk[4 * i + 1],
                    chunk[4 * i + 2],
                    chunk[4 * i + 3],
                ]);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let temp1 = h
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(Self::K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let temp2 = s0.wrapping_add(maj);

                h = g;
                g = f;
                f = e;
                e = d.wrapping_add(temp1);
                d = c;
                c = b;
                b = a;
                a = temp1.wrapping_add(temp2);
            }
            state[0] = state[0].wrapping_add(a);
            state[1] = state[1].wrapping_add(b);
            state[2] = state[2].wrapping_add(c);
            state[3] = state[3].wrapping_add(d);
            state[4] = state[4].wrapping_add(e);
            state[5] = state[5].wrapping_add(f);
            state[6] = state[6].wrapping_add(g);
            state[7] = state[7].wrapping_add(h);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "sha2")]
    unsafe fn compress_blocks_hw(state: &mut [u32; 8], data: &[u8]) {
        use std::arch::aarch64::*;
        unsafe {
            let mut s0 = vld1q_u32(state.as_ptr());
            let mut s1 = vld1q_u32(state.as_ptr().add(4));
            let k = Self::K.as_ptr();
            for chunk in data.chunks_exact(64) {
                let mut m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(chunk.as_ptr())));
                let mut m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(chunk.as_ptr().add(16))));
                let mut m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(chunk.as_ptr().add(32))));
                let mut m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(chunk.as_ptr().add(48))));
                let a0 = s0;
                let a1 = s1;

                macro_rules! round4 {
                    ($idx:expr, $m:expr) => {{
                        let wk = vaddq_u32($m, vld1q_u32(k.add($idx)));
                        let t0 = s0;
                        s0 = vsha256hq_u32(s0, s1, wk);
                        s1 = vsha256h2q_u32(s1, t0, wk);
                    }};
                }
                macro_rules! sched4 {
                    ($dst:expr, $m1:expr, $m2:expr, $m3:expr) => {{
                        $dst = vsha256su0q_u32($dst, $m1);
                        $dst = vsha256su1q_u32($dst, $m2, $m3);
                    }};
                }

                round4!(0, m0);  sched4!(m0, m1, m2, m3);
                round4!(4, m1);  sched4!(m1, m2, m3, m0);
                round4!(8, m2);  sched4!(m2, m3, m0, m1);
                round4!(12, m3); sched4!(m3, m0, m1, m2);
                round4!(16, m0); sched4!(m0, m1, m2, m3);
                round4!(20, m1); sched4!(m1, m2, m3, m0);
                round4!(24, m2); sched4!(m2, m3, m0, m1);
                round4!(28, m3); sched4!(m3, m0, m1, m2);
                round4!(32, m0); sched4!(m0, m1, m2, m3);
                round4!(36, m1); sched4!(m1, m2, m3, m0);
                round4!(40, m2); sched4!(m2, m3, m0, m1);
                round4!(44, m3); sched4!(m3, m0, m1, m2);
                round4!(48, m0);
                round4!(52, m1);
                round4!(56, m2);
                round4!(60, m3);

                s0 = vaddq_u32(s0, a0);
                s1 = vaddq_u32(s1, a1);
            }
            vst1q_u32(state.as_mut_ptr(), s0);
            vst1q_u32(state.as_mut_ptr().add(4), s1);
        }
    }

    #[inline(always)]
    fn compress_slice(h: &mut [u32; 8], hw: bool, data: &[u8]) {
        #[cfg(target_arch = "aarch64")]
        if hw {
            // SAFETY: `hw` is checked via `is_aarch64_feature_detected!("sha2")`.
            unsafe {
                Self::compress_blocks_hw(h, data);
            }
            return;
        }
        #[cfg(not(target_arch = "aarch64"))]
        let _ = hw;
        Self::compress_blocks_sw(h, data);
    }

    #[cold]
    #[inline(never)]
    fn flush_full_blocks(&mut self) {
        let full = self.len & !63usize;
        if full > 0 {
            Self::compress_slice(&mut self.h, self.hw, &self.buf[..full]);
            let rem = self.len - full;
            if rem > 0 {
                self.buf.copy_within(full..self.len, 0);
            }
            self.len = rem;
        }
    }

    #[inline(always)]
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.len + data.len() <= SHA_BUF_CAP {
            self.buf[self.len..self.len + data.len()].copy_from_slice(data);
            self.len += data.len();
            return;
        }
        while !data.is_empty() {
            if self.len >= SHA_BUF_CAP - 64 {
                self.flush_full_blocks();
            }
            let space = SHA_BUF_CAP - self.len;
            let take = data.len().min(space);
            self.buf[self.len..self.len + take].copy_from_slice(&data[..take]);
            self.len += take;
            data = &data[take..];
        }
    }

    #[inline(always)]
    pub fn update_u8(&mut self, v: u8) {
        if self.len >= SHA_BUF_CAP {
            self.flush_full_blocks();
        }
        self.buf[self.len] = v;
        self.len += 1;
        self.total_bytes = self.total_bytes.wrapping_add(1);
    }

    #[inline(always)]
    pub fn update_u16(&mut self, v: u16) {
        if self.len + 2 > SHA_BUF_CAP {
            self.flush_full_blocks();
        }
        self.buf[self.len..self.len + 2].copy_from_slice(&v.to_le_bytes());
        self.len += 2;
        self.total_bytes = self.total_bytes.wrapping_add(2);
    }

    #[inline(always)]
    pub fn update_u32(&mut self, v: u32) {
        if self.len + 4 > SHA_BUF_CAP {
            self.flush_full_blocks();
        }
        self.buf[self.len..self.len + 4].copy_from_slice(&v.to_le_bytes());
        self.len += 4;
        self.total_bytes = self.total_bytes.wrapping_add(4);
    }

    #[inline(always)]
    pub fn update_u64(&mut self, v: u64) {
        if self.len + 8 > SHA_BUF_CAP {
            self.flush_full_blocks();
        }
        self.buf[self.len..self.len + 8].copy_from_slice(&v.to_le_bytes());
        self.len += 8;
        self.total_bytes = self.total_bytes.wrapping_add(8);
    }

    #[inline(always)]
    pub fn update_i128(&mut self, v: i128) {
        if self.len + 16 > SHA_BUF_CAP {
            self.flush_full_blocks();
        }
        self.buf[self.len..self.len + 16].copy_from_slice(&v.to_le_bytes());
        self.len += 16;
        self.total_bytes = self.total_bytes.wrapping_add(16);
    }

    #[inline(always)]
    fn update_bound_compact(&mut self, lo: i128, hi: i128) {
        if lo >= (i64::MIN as i128) && hi <= (i64::MAX as i128) {
            if self.len + 17 > SHA_BUF_CAP {
                self.flush_full_blocks();
            }
            self.buf[self.len] = 1;
            self.buf[self.len + 1..self.len + 9].copy_from_slice(&(lo as i64).to_le_bytes());
            self.buf[self.len + 9..self.len + 17].copy_from_slice(&(hi as i64).to_le_bytes());
            self.len += 17;
            self.total_bytes = self.total_bytes.wrapping_add(17);
        } else {
            self.update_u8(2);
            self.update_i128(lo);
            self.update_i128(hi);
        }
    }

    #[inline(always)]
    pub fn update_bytes_lp(&mut self, data: &[u8]) {
        self.update_u32(data.len() as u32);
        self.update(data);
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.flush_full_blocks();
        self.buf[self.len] = 0x80;
        self.len += 1;
        if self.len > 56 {
            self.buf[self.len..64].fill(0);
            Self::compress_slice(&mut self.h, self.hw, &self.buf[..64]);
            self.len = 0;
        }
        self.buf[self.len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress_slice(&mut self.h, self.hw, &self.buf[..64]);

        let mut out = [0u8; 32];
        for i in 0..8 {
            out[4 * i..4 * i + 4].copy_from_slice(&self.h[i].to_be_bytes());
        }
        out
    }
}

#[inline(always)]
fn fold_mix(a: u64, b: u64) -> u64 {
    let prod = ((a ^ 0x9e37_79b9_7f4a_7c15) as u128)
        .wrapping_mul((b ^ 0xbf58_476d_1ce4_e5b9) as u128);
    (prod as u64) ^ ((prod >> 64) as u64)
}

#[inline(always)]
pub fn hash_str_fast(s: &str, seed: u64) -> u64 {
    let bytes = s.as_bytes();
    let mut h = fold_mix(seed, bytes.len() as u64);
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let v = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h = fold_mix(h, v);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= (b as u64) << (i * 8);
        }
        h = fold_mix(h, tail);
    }
    h
}

fn validate_const_float_bits_raw(bits: u64, width: u16) -> Result<(), String> {
    match width {
        16 => {
            if bits > 0xFFFF {
                return Err(format!(
                    "ConstFloat(16) upper-bit garbage REJECTED (E3): bits=0x{bits:x} > 0xFFFF"
                ));
            }
            Ok(())
        }
        32 => {
            if bits > 0xFFFF_FFFF {
                return Err(format!(
                    "ConstFloat(32) upper-bit garbage REJECTED (E3): bits=0x{bits:x} > 0xFFFFFFFF"
                ));
            }
            Ok(())
        }
        64 => Ok(()),
        _ => Err(format!("Unsupported ConstFloat width {width}")),
    }
}

fn validate_const_float_value_bits(value: f64, bits: u64, width: u16) -> Result<(), String> {
    validate_const_float_bits_raw(bits, width)?;
    crate::verify::validate_const_float_bits(value, bits, width).map_err(|e| e.to_string())
}

// ----------------------------------------------------------------------------
// 2. Hardened EffectMask [PW4-4, PW5-EFFECT-1, PW5-EFFECT-2], Compact ValueType
// ----------------------------------------------------------------------------
pub mod effect_bits {
    pub const PURE: u16 = phase_hir::effect::PURE;
    pub const MEM_READ: u16 = phase_hir::effect::MEM_READ;
    pub const MEM_WRITE: u16 = phase_hir::effect::MEM_WRITE;
    pub const REGION_ALLOC: u16 = phase_hir::effect::REGION_ALLOC;
    pub const PARALLEL_FORK: u16 = phase_hir::effect::PARALLEL_FORK;
    pub const QUANTUM_UNITARY: u16 = phase_hir::effect::QUANTUM_UNITARY;
    pub const QUANTUM_MEASURE: u16 = phase_hir::effect::QUANTUM_MEASURE;
    pub const FFI_CALL: u16 = phase_hir::effect::FFI_CALL;
    pub const UNSAFE_OP: u16 = phase_hir::effect::UNSAFE_OP;
    pub const TENSOR_AD: u16 = phase_hir::effect::TENSOR_AD;
    pub const MAY_TRAP: u16 = 0x0400;

    pub const ALL_KNOWN_BITS: u16 = PURE
        | MEM_READ
        | MEM_WRITE
        | REGION_ALLOC
        | PARALLEL_FORK
        | QUANTUM_UNITARY
        | QUANTUM_MEASURE
        | FFI_CALL
        | UNSAFE_OP
        | TENSOR_AD
        | MAY_TRAP;

    /// [PW5-EFFECT-1] STRICT allowlist: ONLY `PURE` is reorderable/erasable!
    pub const REORDERABLE_PURE_ALLOWED: u16 = PURE;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StrictEffectMask(pub u16);

impl StrictEffectMask {
    /// [PW4-4 + PW5-EFFECT-2] Rejects empty `0x0000`, unknown high bits, AND contradictory `PURE | <other>`.
    #[inline]
    pub const fn validate(self) -> Result<(), u16> {
        if self.0 == 0
            || (self.0 & !effect_bits::ALL_KNOWN_BITS) != 0
            || ((self.0 & effect_bits::PURE) != 0 && self.0 != effect_bits::PURE)
        {
            Err(self.0)
        } else {
            Ok(())
        }
    }

    /// [PW5-EFFECT-1] Strictly `PURE` only (excludes `MEM_READ` and all other effects).
    #[inline]
    pub const fn is_reorderable_pure(self) -> bool {
        self.0 == effect_bits::REORDERABLE_PURE_ALLOWED
    }
}

#[inline]
fn target_tag(t: ExecutionTarget) -> u8 {
    match t {
        ExecutionTarget::Scalar => 1,
        ExecutionTarget::NeonSimd => 2,
        ExecutionTarget::Sme2Fmopa32x32 => 3,
        ExecutionTarget::GcdParallel => 4,
        ExecutionTarget::Metal4Gpu => 5,
    }
}

fn target_from_tag(t: u8) -> Result<ExecutionTarget, String> {
    match t {
        1 => Ok(ExecutionTarget::Scalar),
        2 => Ok(ExecutionTarget::NeonSimd),
        3 => Ok(ExecutionTarget::Sme2Fmopa32x32),
        4 => Ok(ExecutionTarget::GcdParallel),
        5 => Ok(ExecutionTarget::Metal4Gpu),
        _ => Err(format!("Invalid ExecutionTarget tag {t}")),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FpContract {
    StrictIeee754 = 0,
    ContractFma = 1,
    ParReduce = 2,
    FastMath = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValueType {
    Int { signed: bool, bits: u16 },
    Float(u16),
    Bool,
    Tensor { elem_bits: u16, is_float: bool, rank: u8 },
    Unit,
    Opaque,
}

impl ValueType {
    #[inline(always)]
    pub fn int_range(signed: bool, bits: u16) -> Result<(i128, i128), String> {
        match (signed, bits) {
            (true, 8) => Ok((i8::MIN as i128, i8::MAX as i128)),
            (true, 16) => Ok((i16::MIN as i128, i16::MAX as i128)),
            (true, 32) => Ok((i32::MIN as i128, i32::MAX as i128)),
            (true, 64) => Ok((i64::MIN as i128, i64::MAX as i128)),
            (false, 8) => Ok((0, u8::MAX as i128)),
            (false, 16) => Ok((0, u16::MAX as i128)),
            (false, 32) => Ok((0, u32::MAX as i128)),
            (false, 64) => Ok((0, u64::MAX as i128)),
            _ => Err(format!("Unsupported integer width signed={signed} bits={bits}")),
        }
    }

    #[inline(always)]
    pub fn is_valid(self) -> bool {
        match self {
            ValueType::Int { bits, .. } => matches!(bits, 8 | 16 | 32 | 64),
            ValueType::Float(w) => matches!(w, 16 | 32 | 64),
            ValueType::Bool | ValueType::Unit | ValueType::Opaque => true,
            ValueType::Tensor { elem_bits, rank, .. } => {
                matches!(elem_bits, 8 | 16 | 32 | 64) && rank <= 16
            }
        }
    }

    #[inline(always)]
    pub fn is_float_like(self) -> bool {
        matches!(self, ValueType::Float(_) | ValueType::Tensor { is_float: true, .. })
    }

    #[inline(always)]
    pub fn is_int(self) -> bool {
        matches!(self, ValueType::Int { .. })
    }

    #[inline(always)]
    pub fn is_numeric(self) -> bool {
        matches!(self, ValueType::Int { .. } | ValueType::Float(_) | ValueType::Tensor { .. })
    }

    #[inline(always)]
    pub fn packed_u32(self) -> u32 {
        match self {
            ValueType::Int { signed, bits } => 1 | ((signed as u32) << 4) | ((bits as u32) << 8),
            ValueType::Float(w) => 2 | ((w as u32) << 8),
            ValueType::Bool => 3,
            ValueType::Tensor { elem_bits, is_float, rank } => {
                4 | ((is_float as u32) << 4) | ((rank as u32) << 8) | ((elem_bits as u32) << 16)
            }
            ValueType::Unit => 5,
            ValueType::Opaque => 6,
        }
    }

    #[inline(always)]
    pub fn packed_u64(self) -> u64 {
        self.packed_u32() as u64
    }
}

pub use phase_egraph::EGraphNodeOpt;

// ----------------------------------------------------------------------------
// 3. Compact 32B Typed Expression Arena + Index-Only L1 Intern/Sym Tables
// ----------------------------------------------------------------------------
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExprId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ProofId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SymId(pub u32);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FusedMbrData {
    pub a: ExprId,
    pub b: ExprId,
    pub bias: ExprId,
    pub tile: Option<(u32, u32)>,
    pub shape_hint: Option<(usize, usize, usize)>,
    pub target: ExecutionTarget,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CallData {
    pub name: SymId,
    pub effect_mask: u16,
    pub args: Vec<ExprId>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EcsStepSpecData {
    pub px: SymId,
    pub py: SymId,
    pub pz: SymId,
    pub vx: SymId,
    pub vy: SymId,
    pub vz: SymId,
    pub mass: SymId,
    pub energy: SymId,
    pub dt: ExprId,
    pub damping: ExprId,
    pub gravity: ExprId,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EcsBodyData {
    pub px_rhs: ExprId,
    pub py_rhs: ExprId,
    pub pz_rhs: ExprId,
    pub vx_rhs: ExprId,
    pub vy_rhs: ExprId,
    pub vz_rhs: ExprId,
    pub e_rhs: ExprId,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ExprOp {
    Var(SymId),
    Opaque(SymId),
    ConstInt { lo: u64, hi: i64, signed: bool, bits: u16 },
    ConstFloat { bits: u64, width: u16 },
    ConstBool(bool),
    Add(ExprId, ExprId),
    Sub(ExprId, ExprId),
    Mul(ExprId, ExprId),
    Div(ExprId, ExprId),
    Rem(ExprId, ExprId),
    Shl(ExprId, ExprId),
    ShrU(ExprId, ExprId),
    Fma(ExprId, ExprId, ExprId),
    MatMul(ExprId, ExprId),
    BiasAdd(ExprId, ExprId),
    MaxZero(ExprId),
    FusedMatMulBiasRelu(Box<FusedMbrData>),
    SliceRead { buf: SymId, idx: ExprId },
    RegionAlloc(SymId),
    Call(Box<CallData>),
    EcsStepSpec(Box<EcsStepSpecData>),
    EcsBody(Box<EcsBodyData>),
}

impl ExprOp {
    #[inline(always)]
    pub fn const_int(value: i128, signed: bool, bits: u16) -> Self {
        Self::ConstInt {
            lo: value as u64,
            hi: (value >> 64) as i64,
            signed,
            bits,
        }
    }

    #[inline(always)]
    pub fn decode_i128(lo: u64, hi: i64) -> i128 {
        (lo as u128 | ((hi as u128) << 64)) as i128
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArenaExpr {
    pub op: ExprOp,
    pub ty: ValueType,
}

impl ArenaExpr {
    #[inline(always)]
    pub fn fast_hash(&self, seed: u64) -> u64 {
        let h = fold_mix(seed, self.ty.packed_u64());
        match &self.op {
            ExprOp::Var(s) => fold_mix(h, 1 | ((s.0 as u64) << 8)),
            ExprOp::Opaque(s) => fold_mix(h, 2 | ((s.0 as u64) << 8)),
            ExprOp::ConstInt { lo, hi, signed, bits } => {
                let h1 = fold_mix(h, 3 | ((*signed as u64) << 8) | ((*bits as u64) << 16));
                fold_mix(fold_mix(h1, *lo), *hi as u64)
            }
            ExprOp::ConstFloat { bits, width } => {
                fold_mix(fold_mix(h, 4 | ((*width as u64) << 8)), *bits)
            }
            ExprOp::ConstBool(b) => fold_mix(h, 5 | ((*b as u64) << 8)),
            ExprOp::Add(a, b) => fold_mix(h, 6 | ((a.0 as u64) << 8) | ((b.0 as u64) << 36)),
            ExprOp::Sub(a, b) => fold_mix(h, 7 | ((a.0 as u64) << 8) | ((b.0 as u64) << 36)),
            ExprOp::Mul(a, b) => fold_mix(h, 8 | ((a.0 as u64) << 8) | ((b.0 as u64) << 36)),
            ExprOp::Div(a, b) => fold_mix(h, 9 | ((a.0 as u64) << 8) | ((b.0 as u64) << 36)),
            ExprOp::Rem(a, b) => fold_mix(h, 10 | ((a.0 as u64) << 8) | ((b.0 as u64) << 36)),
            ExprOp::Shl(a, b) => fold_mix(h, 11 | ((a.0 as u64) << 8) | ((b.0 as u64) << 36)),
            ExprOp::ShrU(a, b) => fold_mix(h, 12 | ((a.0 as u64) << 8) | ((b.0 as u64) << 36)),
            ExprOp::Fma(a, b, c) => {
                let h1 = fold_mix(h, 13 | ((a.0 as u64) << 8) | ((b.0 as u64) << 36));
                fold_mix(h1, c.0 as u64)
            }
            ExprOp::MatMul(a, b) => fold_mix(h, 14 | ((a.0 as u64) << 8) | ((b.0 as u64) << 36)),
            ExprOp::BiasAdd(a, b) => fold_mix(h, 15 | ((a.0 as u64) << 8) | ((b.0 as u64) << 36)),
            ExprOp::MaxZero(a) => fold_mix(h, 16 | ((a.0 as u64) << 8)),
            ExprOp::SliceRead { buf, idx } => {
                fold_mix(h, 17 | ((buf.0 as u64) << 8) | ((idx.0 as u64) << 36))
            }
            ExprOp::RegionAlloc(r) => fold_mix(h, 18 | ((r.0 as u64) << 8)),
            ExprOp::FusedMatMulBiasRelu(d) => {
                let mut x = fold_mix(h, 19 | ((target_tag(d.target) as u64) << 8));
                x = fold_mix(x, (d.a.0 as u64) | ((d.b.0 as u64) << 32));
                x = fold_mix(x, d.bias.0 as u64);
                if let Some((tm, tn)) = d.tile {
                    x = fold_mix(x, (tm as u64) | ((tn as u64) << 32) | 1);
                }
                if let Some((m, n, k)) = d.shape_hint {
                    x = fold_mix(
                        fold_mix(x, m as u64),
                        (n as u64) ^ (k as u64).rotate_left(17),
                    );
                }
                x
            }
            ExprOp::Call(d) => {
                let mut x = fold_mix(
                    h,
                    20 | ((d.name.0 as u64) << 8) | ((d.effect_mask as u64) << 40),
                );
                x = fold_mix(x, d.args.len() as u64);
                for &a in &d.args {
                    x = fold_mix(x, a.0 as u64);
                }
                x
            }
            ExprOp::EcsStepSpec(d) => {
                let mut x = fold_mix(h, 21 | ((d.px.0 as u64) << 8));
                for v in [
                    d.py.0, d.pz.0, d.vx.0, d.vy.0, d.vz.0, d.mass.0, d.energy.0, d.dt.0,
                    d.damping.0, d.gravity.0,
                ] {
                    x = fold_mix(x, v as u64);
                }
                x
            }
            ExprOp::EcsBody(d) => {
                let mut x = fold_mix(h, 22 | ((d.px_rhs.0 as u64) << 8));
                for v in [
                    d.py_rhs.0, d.pz_rhs.0, d.vx_rhs.0, d.vy_rhs.0, d.vz_rhs.0, d.e_rhs.0,
                ] {
                    x = fold_mix(x, v as u64);
                }
                x
            }
        }
    }
}

/// [PW4-2 + PW5-RECEIPT] Canonically ordered TrustedVarEnv (BTreeMap/BTreeSet)
/// hashed with zero sorting/allocation into every witness SHA-256 receipt!
#[derive(Clone, Debug, Default)]
pub struct TrustedVarEnvV6 {
    pub reassigned_vars: BTreeSet<String>,
    pub var_int_bounds: BTreeMap<String, (i128, i128)>,
    pub slice_min_lens: BTreeMap<String, i128>,
    pub slice_len_vars: BTreeMap<String, String>,
    pub var_lt_vars: BTreeSet<(String, String)>,
}

impl TrustedVarEnvV6 {
    pub fn validate(&self) -> Result<(), String> {
        for (name, &(lo, hi)) in &self.var_int_bounds {
            if lo > hi {
                return Err(format!(
                    "Invalid TrustedVarEnv bound [{lo}, {hi}] for `{name}` (lo > hi)"
                ));
            }
        }
        for (buf, &min_len) in &self.slice_min_lens {
            if min_len < 0 {
                return Err(format!(
                    "Invalid TrustedVarEnv slice_min_len {min_len} < 0 for `{buf}` (PW4-2)"
                ));
            }
        }
        Ok(())
    }

    pub fn hash_into(&self, h: &mut Sha256) {
        h.update_bytes_lp(b"TRUSTED-VAR-ENV-V6");
        h.update_u64(self.reassigned_vars.len() as u64);
        for v in &self.reassigned_vars {
            h.update_bytes_lp(v.as_bytes());
        }
        h.update_u32(self.var_int_bounds.len() as u32);
        for (k, &(lo, hi)) in &self.var_int_bounds {
            h.update_bytes_lp(k.as_bytes());
            h.update_bound_compact(lo, hi);
        }
        h.update_u64(self.slice_min_lens.len() as u64);
        for (k, &min_len) in &self.slice_min_lens {
            h.update_bytes_lp(k.as_bytes());
            h.update_i128(min_len);
        }
        h.update_u64(self.slice_len_vars.len() as u64);
        for (k, v) in &self.slice_len_vars {
            h.update_bytes_lp(k.as_bytes());
            h.update_bytes_lp(v.as_bytes());
        }
        h.update_u64(self.var_lt_vars.len() as u64);
        for (lhs, rhs) in &self.var_lt_vars {
            h.update_bytes_lp(lhs.as_bytes());
            h.update_bytes_lp(rhs.as_bytes());
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BoundSlot {
    lo: i128,
    hi: i128,
}

impl BoundSlot {
    const NONE: Self = Self { lo: 1, hi: 0 };
    #[inline(always)]
    fn some(lo: i128, hi: i128) -> Self {
        Self { lo, hi }
    }
    #[inline(always)]
    fn get(self) -> Option<(i128, i128)> {
        if self.lo <= self.hi {
            Some((self.lo, self.hi))
        } else {
            None
        }
    }
}

pub struct ColdExprArena {
    pub nodes: Vec<ArenaExpr>,
    pub intern_slots: Vec<u32>,
    pub intern_count: usize,
    pub id_to_sym: Vec<String>,
    pub sym_slots: Vec<u32>,
    pub sym_count: usize,
    pub hash_seed: u64,

    total_cache: Vec<u8>,
    derived_bounds: Vec<BoundSlot>,
    derived_slice_inbounds: Vec<bool>,

    seen_scratch: Vec<bool>,
    sym_var_bounds: Vec<BoundSlot>,
    sym_slice_min_len: Vec<i128>,
    sym_slice_len_id: Vec<u32>,
    sym_reassigned: Vec<bool>,
    sym_var_lt_lens: Vec<(SymId, u32)>,
}

impl Default for ColdExprArena {
    fn default() -> Self {
        Self::new()
    }
}

impl ColdExprArena {
    pub fn new() -> Self {
        Self::new_with_seed(0x243f_6a88_85a3_08d3)
    }

    pub fn new_with_seed(seed: u64) -> Self {
        Self {
            nodes: Vec::new(),
            intern_slots: Vec::new(),
            intern_count: 0,
            id_to_sym: Vec::new(),
            sym_slots: Vec::new(),
            sym_count: 0,
            hash_seed: seed,
            total_cache: Vec::new(),
            derived_bounds: Vec::new(),
            derived_slice_inbounds: Vec::new(),
            seen_scratch: Vec::new(),
            sym_var_bounds: Vec::new(),
            sym_slice_min_len: Vec::new(),
            sym_slice_len_id: Vec::new(),
            sym_reassigned: Vec::new(),
            sym_var_lt_lens: Vec::new(),
        }
    }

    pub fn from_cold_parts(nodes: Vec<ArenaExpr>, id_to_sym: Vec<String>, seed: u64) -> Self {
        Self {
            nodes,
            intern_slots: Vec::new(),
            intern_count: 0,
            id_to_sym,
            sym_slots: Vec::new(),
            sym_count: 0,
            hash_seed: seed,
            total_cache: Vec::new(),
            derived_bounds: Vec::new(),
            derived_slice_inbounds: Vec::new(),
            seen_scratch: Vec::new(),
            sym_var_bounds: Vec::new(),
            sym_slice_min_len: Vec::new(),
            sym_slice_len_id: Vec::new(),
            sym_reassigned: Vec::new(),
            sym_var_lt_lens: Vec::new(),
        }
    }

    #[inline(always)]
    fn table_cap_for(n: usize) -> usize {
        (n.saturating_mul(2)).max(16).next_power_of_two()
    }

    #[inline(always)]
    fn pack_slot(idx: usize, hash: u64) -> u32 {
        (((hash >> 56) as u32) << 24) | ((idx as u32) + 1)
    }

    #[inline(always)]
    fn slot_idx(slot: u32) -> usize {
        ((slot & 0x00FF_FFFF) - 1) as usize
    }

    #[inline(always)]
    fn slot_fp(slot: u32) -> u32 {
        slot >> 24
    }

    fn rebuild_sym_slots(&mut self) -> Result<(), String> {
        let ns = self.id_to_sym.len();
        if ns >= 0x00FF_FFFF {
            return Err("Too many symbols (>16M)".into());
        }
        if ns == 0 {
            self.sym_slots.clear();
            self.sym_count = 0;
            return Ok(());
        }
        let cap = Self::table_cap_for(ns);
        self.sym_slots.clear();
        self.sym_slots.resize(cap, 0);
        let mask = cap - 1;
        let seed = self.hash_seed;
        for si in 0..ns {
            let name = self.id_to_sym[si].as_str();
            let h = hash_str_fast(name, seed);
            let fp = (h >> 56) as u32;
            let mut pos = (h as usize) & mask;
            loop {
                let slot = self.sym_slots[pos];
                if slot == 0 {
                    self.sym_slots[pos] = Self::pack_slot(si, h);
                    break;
                }
                if Self::slot_fp(slot) == fp && self.id_to_sym[Self::slot_idx(slot)] == name {
                    return Err(format!(
                        "Duplicate symbol `{name}` at SymId({si}) REJECTED (PW4-1)"
                    ));
                }
                pos = (pos + 1) & mask;
            }
        }
        self.sym_count = ns;
        Ok(())
    }

    #[inline(always)]
    pub fn sym_lookup(&self, s: &str) -> Option<SymId> {
        let cap = self.sym_slots.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let h = hash_str_fast(s, self.hash_seed);
        let fp = (h >> 56) as u32;
        let mut pos = (h as usize) & mask;
        loop {
            let slot = self.sym_slots[pos];
            if slot == 0 {
                return None;
            }
            if Self::slot_fp(slot) == fp {
                let idx = Self::slot_idx(slot);
                if idx < self.id_to_sym.len() && self.id_to_sym[idx] == s {
                    return Some(SymId(idx as u32));
                }
            }
            pos = (pos + 1) & mask;
        }
    }

    pub fn sym(&mut self, s: &str) -> SymId {
        if self.sym_slots.is_empty() && !self.id_to_sym.is_empty() {
            if self.rebuild_sym_slots().is_err() {
                if let Some(pos) = self.id_to_sym.iter().position(|x| x == s) {
                    return SymId(pos as u32);
                }
                let id = SymId(self.id_to_sym.len() as u32);
                self.id_to_sym.push(s.to_string());
                return id;
            }
        }
        if let Some(id) = self.sym_lookup(s) {
            return id;
        }
        let id = SymId(self.id_to_sym.len() as u32);
        self.id_to_sym.push(s.to_string());
        if (self.sym_count + 1) * 2 > self.sym_slots.len() {
            if self.rebuild_sym_slots().is_err() {
                // Corrupt duplicate table pre-existed in cold arena; keep table empty so
                // validate_or_rebuild_syms() deterministically rejects it later without panicking.
                self.sym_slots.clear();
                self.sym_count = 0;
            }
        } else {
            let mask = self.sym_slots.len() - 1;
            let h = hash_str_fast(s, self.hash_seed);
            let mut pos = (h as usize) & mask;
            while self.sym_slots[pos] != 0 {
                pos = (pos + 1) & mask;
            }
            self.sym_slots[pos] = Self::pack_slot(id.0 as usize, h);
            self.sym_count += 1;
        }
        id
    }

    #[inline(always)]
    fn intern_lookup(&self, key: &ArenaExpr) -> Option<ExprId> {
        let cap = self.intern_slots.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let h = key.fast_hash(self.hash_seed);
        let fp = (h >> 56) as u32;
        let mut pos = (h as usize) & mask;
        loop {
            let slot = self.intern_slots[pos];
            if slot == 0 {
                return None;
            }
            if Self::slot_fp(slot) == fp {
                let idx = Self::slot_idx(slot);
                if idx < self.nodes.len() && self.nodes[idx] == *key {
                    return Some(ExprId(idx as u32));
                }
            }
            pos = (pos + 1) & mask;
        }
    }

    pub fn grow_intern_slots(&mut self) {
        let n = self.nodes.len();
        let cap = Self::table_cap_for(n);
        self.intern_slots.clear();
        self.intern_slots.resize(cap, 0);
        let mask = cap - 1;
        let seed = self.hash_seed;
        for idx in 0..n {
            let h = self.nodes[idx].fast_hash(seed);
            let mut pos = (h as usize) & mask;
            while self.intern_slots[pos] != 0 {
                pos = (pos + 1) & mask;
            }
            self.intern_slots[pos] = Self::pack_slot(idx, h);
        }
        self.intern_count = n;
    }

    #[inline(always)]
    fn check_sym(&self, s: SymId) -> Result<&str, String> {
        self.id_to_sym
            .get(s.0 as usize)
            .map(|x| x.as_str())
            .ok_or_else(|| format!("Invalid SymId {s:?}"))
    }

    fn check_ecs_buffers_disjoint(&self, bufs: [SymId; 8]) -> Result<(), String> {
        let mut names = [""; 8];
        for (i, &s) in bufs.iter().enumerate() {
            names[i] = self.check_sym(s)?;
        }
        for i in 0..8 {
            for j in (i + 1)..8 {
                if bufs[i] == bufs[j] || names[i] == names[j] {
                    return Err(format!(
                        "EcsStepSpec buffer aliasing REJECTED (E6b): buffer slot {i} and slot {j} alias `{}`!",
                        names[i]
                    ));
                }
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn validate_node_at(&self, node: &ArenaExpr, node_idx: usize) -> Result<(), String> {
        if !node.ty.is_valid() {
            return Err(format!("Invalid ValueType {:?} at node {node_idx}", node.ty));
        }
        let child_ty = |cid: ExprId| -> Result<ValueType, String> {
            let cidx = cid.0 as usize;
            if cidx >= node_idx || cidx >= self.nodes.len() {
                return Err(format!(
                    "ExprArena DAG violation: node {node_idx} references non-preceding child {cid:?}"
                ));
            }
            Ok(self.nodes[cidx].ty)
        };

        match &node.op {
            ExprOp::Var(s) => {
                self.check_sym(*s)?;
            }
            ExprOp::Opaque(s) => {
                self.check_sym(*s)?;
                if node.ty != ValueType::Opaque {
                    return Err(format!(
                        "Opaque op must have ValueType::Opaque, got {:?}",
                        node.ty
                    ));
                }
            }
            ExprOp::ConstInt { lo, hi, signed, bits } => {
                if node.ty != (ValueType::Int { signed: *signed, bits: *bits }) {
                    return Err(format!(
                        "ConstInt type mismatch: op=({signed},{bits}) vs ty={:?}",
                        node.ty
                    ));
                }
                let val = ExprOp::decode_i128(*lo, *hi);
                let (wlo, whi) = ValueType::int_range(*signed, *bits)?;
                if val < wlo || val > whi {
                    return Err(format!(
                        "ConstInt {val} out of range for signed={signed} bits={bits}"
                    ));
                }
            }
            ExprOp::ConstFloat { bits, width } => {
                if node.ty != ValueType::Float(*width) {
                    return Err(format!(
                        "ConstFloat width mismatch: {width} vs {:?}",
                        node.ty
                    ));
                }
                validate_const_float_bits_raw(*bits, *width)?;
            }
            ExprOp::ConstBool(_) => {
                if node.ty != ValueType::Bool {
                    return Err(format!("ConstBool type mismatch: {:?}", node.ty));
                }
            }
            ExprOp::Add(a, b) | ExprOp::Sub(a, b) | ExprOp::Mul(a, b) => {
                let (ta, tb) = (child_ty(*a)?, child_ty(*b)?);
                if !node.ty.is_numeric() {
                    return Err(format!("Arithmetic op on non-numeric type {:?}", node.ty));
                }
                if ta != node.ty || tb != node.ty {
                    return Err(format!(
                        "ExprArena child-type mismatch in binop: node={:?}, lhs={ta:?}, rhs={tb:?}",
                        node.ty
                    ));
                }
            }
            ExprOp::Div(a, b) | ExprOp::Rem(a, b) => {
                let (ta, tb) = (child_ty(*a)?, child_ty(*b)?);
                if !(node.ty.is_int() || matches!(node.ty, ValueType::Float(_))) {
                    return Err(format!(
                        "Div/Rem requires scalar Int/Float, got {:?}",
                        node.ty
                    ));
                }
                if ta != node.ty || tb != node.ty {
                    return Err(format!(
                        "ExprArena child-type mismatch in Div/Rem: node={:?}, lhs={ta:?}, rhs={tb:?}",
                        node.ty
                    ));
                }
            }
            ExprOp::Shl(a, b) | ExprOp::ShrU(a, b) => {
                let (ta, tb) = (child_ty(*a)?, child_ty(*b)?);
                if !node.ty.is_int() || ta != node.ty || !tb.is_int() {
                    return Err(format!(
                        "ExprArena shift type mismatch: node={:?}, lhs={ta:?}, rhs={tb:?}",
                        node.ty
                    ));
                }
            }
            ExprOp::Fma(a, b, c) => {
                let (ta, tb, tc) = (child_ty(*a)?, child_ty(*b)?, child_ty(*c)?);
                if !node.ty.is_float_like() || ta != node.ty || tb != node.ty || tc != node.ty {
                    return Err(format!(
                        "ExprArena Fma type mismatch: node={:?}, args=({ta:?},{tb:?},{tc:?})",
                        node.ty
                    ));
                }
            }
            ExprOp::MatMul(a, b) => {
                let (ta, tb) = (child_ty(*a)?, child_ty(*b)?);
                match node.ty {
                    ValueType::Tensor { rank, .. } if rank >= 2 => {}
                    _ => {
                        return Err(format!(
                            "MatMul requires Tensor rank>=2, got {:?}",
                            node.ty
                        ));
                    }
                }
                if ta != node.ty || tb != node.ty {
                    return Err(format!(
                        "MatMul child type mismatch: {:?} vs ({ta:?}, {tb:?})",
                        node.ty
                    ));
                }
            }
            ExprOp::BiasAdd(mm, bias) => {
                let (tm, tbi) = (child_ty(*mm)?, child_ty(*bias)?);
                match node.ty {
                    ValueType::Tensor { elem_bits, is_float, rank } if rank >= 2 => {
                        if tm != node.ty {
                            return Err(format!(
                                "BiasAdd LHS type mismatch (E4): node={:?}, lhs={tm:?}",
                                node.ty
                            ));
                        }
                        let bias_ok = tbi == node.ty
                            || tbi == ValueType::Tensor { elem_bits, is_float, rank: 1 };
                        if !bias_ok {
                            return Err(format!(
                                "BiasAdd bias broadcast type mismatch (E4): expected {:?} or rank-1 matching elem, got {tbi:?}",
                                node.ty
                            ));
                        }
                    }
                    _ => {
                        return Err(format!(
                            "BiasAdd requires Tensor rank>=2, got {:?}",
                            node.ty
                        ));
                    }
                }
            }
            ExprOp::MaxZero(a) => {
                let ta = child_ty(*a)?;
                if !node.ty.is_float_like() || ta != node.ty {
                    return Err(format!(
                        "MaxZero type mismatch: node={:?}, child={ta:?}",
                        node.ty
                    ));
                }
            }
            ExprOp::FusedMatMulBiasRelu(d) => {
                let (ta, tb, tbi) = (child_ty(d.a)?, child_ty(d.b)?, child_ty(d.bias)?);
                if let Some((tm, tn)) = d.tile {
                    if tm == 0 || tn == 0 {
                        return Err(format!(
                            "FusedMatMulBiasRelu invalid zero tile ({tm}, {tn}) REJECTED (E4)"
                        ));
                    }
                }
                if let Some((m, n, k)) = d.shape_hint {
                    if m == 0 || n == 0 || k == 0 {
                        return Err(format!(
                            "FusedMatMulBiasRelu invalid zero shape_hint ({m},{n},{k}) REJECTED (E4)"
                        ));
                    }
                }
                match node.ty {
                    ValueType::Tensor { elem_bits, is_float, rank } if is_float && rank >= 2 => {
                        if ta != node.ty || tb != node.ty {
                            return Err(format!(
                                "FusedMatMulBiasRelu A/B type mismatch: {:?} vs ({ta:?}, {tb:?})",
                                node.ty
                            ));
                        }
                        let bias_ok = tbi == node.ty
                            || tbi == ValueType::Tensor { elem_bits, is_float, rank: 1 };
                        if !bias_ok {
                            return Err(format!(
                                "FusedMatMulBiasRelu bias type mismatch (E4): {tbi:?}"
                            ));
                        }
                    }
                    _ => {
                        return Err(format!(
                            "FusedMatMulBiasRelu requires float Tensor rank>=2, got {:?}",
                            node.ty
                        ));
                    }
                }
            }
            ExprOp::SliceRead { buf, idx } => {
                self.check_sym(*buf)?;
                let ti = child_ty(*idx)?;
                if !ti.is_int() {
                    return Err(format!("SliceRead index must be Int, got {ti:?}"));
                }
                if matches!(node.ty, ValueType::Unit) {
                    return Err("SliceRead cannot yield Unit".into());
                }
            }
            ExprOp::RegionAlloc(r) => {
                self.check_sym(*r)?;
            }
            ExprOp::Call(d) => {
                let fname = self.check_sym(d.name)?;
                if StrictEffectMask(d.effect_mask).validate().is_err() {
                    return Err(format!(
                        "Call({fname}, effect_mask=0x{:04x}) invalid/unknown/contradictory effect_mask REJECTED (PW4-4/PW5-EFFECT-2)",
                        d.effect_mask
                    ));
                }
                for &a in &d.args {
                    let _ = child_ty(a)?;
                }
            }
            ExprOp::EcsStepSpec(d) => {
                self.check_ecs_buffers_disjoint([
                    d.px, d.py, d.pz, d.vx, d.vy, d.vz, d.mass, d.energy,
                ])?;
                let f32t = ValueType::Float(32);
                if node.ty != ValueType::Unit {
                    return Err(format!(
                        "EcsStepSpec must have Unit type, got {:?}",
                        node.ty
                    ));
                }
                if child_ty(d.dt)? != f32t
                    || child_ty(d.damping)? != f32t
                    || child_ty(d.gravity)? != f32t
                {
                    return Err("EcsStepSpec dt/damping/gravity must all be Float(32)".into());
                }
            }
            ExprOp::EcsBody(d) => {
                let f32t = ValueType::Float(32);
                if node.ty != ValueType::Unit {
                    return Err(format!("EcsBody must have Unit type, got {:?}", node.ty));
                }
                for cid in [
                    d.px_rhs, d.py_rhs, d.pz_rhs, d.vx_rhs, d.vy_rhs, d.vz_rhs, d.e_rhs,
                ] {
                    if child_ty(cid)? != f32t {
                        return Err(format!("EcsBody RHS {cid:?} must be Float(32)"));
                    }
                }
            }
        }
        Ok(())
    }

    fn validate_or_rebuild_syms(&mut self) -> Result<(), String> {
        let ns = self.id_to_sym.len();
        if self.sym_slots.is_empty() {
            return self.rebuild_sym_slots();
        }
        let cap = self.sym_slots.len();
        if !cap.is_power_of_two() || self.sym_count != ns || cap <= ns {
            return Err(format!(
                "ExprArena sym_slots desync/full REJECTED (PW4-1): sym_count={} != id_to_sym.len()={ns} (cap={cap})",
                self.sym_count
            ));
        }
        self.seen_scratch.resize(ns, false);
        self.seen_scratch[..ns].fill(false);
        let mut non_zero = 0usize;
        for &slot in &self.sym_slots {
            if slot == 0 {
                continue;
            }
            let raw = slot & 0x00FF_FFFF;
            if raw == 0 {
                return Err(format!(
                    "ExprArena sym_slots poisoning REJECTED (PW4-1): bad slot 0x{slot:x}"
                ));
            }
            let si = (raw - 1) as usize;
            if si >= ns || self.seen_scratch[si] {
                return Err(format!(
                    "ExprArena sym_slots poisoning REJECTED (PW4-1): bad/dup slot {slot}"
                ));
            }
            self.seen_scratch[si] = true;
            non_zero += 1;
        }
        if non_zero != ns {
            return Err(format!(
                "ExprArena sym_slots count desync REJECTED (PW4-1): {non_zero} != {ns}"
            ));
        }
        for si in 0..ns {
            if self.sym_lookup(&self.id_to_sym[si]) != Some(SymId(si as u32)) {
                return Err(format!(
                    "ExprArena sym_slots probe poisoning REJECTED (PW4-1): `{}`",
                    self.id_to_sym[si]
                ));
            }
        }
        Ok(())
    }

    /// Fused single-pass cold open-addressed interning + unconditional 0..N validation +
    /// masked warm-table bijection proof (PW6-DEAD-BUG fixed!) + kernel-derived bounds.
    pub fn validate_all_and_derive_bounds(
        &mut self,
        env: Option<&TrustedVarEnvV6>,
    ) -> Result<(), String> {
        let n = self.nodes.len();
        if n >= 0x00FF_FFFF {
            return Err("Arena exceeds 16M node cap".into());
        }

        self.validate_or_rebuild_syms()?;

        let ns = self.id_to_sym.len();
        self.sym_reassigned.clear();
        self.sym_reassigned.resize(ns, false);
        self.sym_var_bounds.clear();
        self.sym_var_bounds.resize(ns, BoundSlot::NONE);
        self.sym_slice_min_len.clear();
        self.sym_slice_min_len.resize(ns, -1);
        self.sym_slice_len_id.clear();
        self.sym_slice_len_id.resize(ns, u32::MAX);
        self.sym_var_lt_lens.clear();

        if let Some(e) = env {
            for rname in &e.reassigned_vars {
                if let Some(sid) = self.sym_lookup(rname) {
                    self.sym_reassigned[sid.0 as usize] = true;
                }
            }
            for (name, &(lo, hi)) in &e.var_int_bounds {
                if lo > hi {
                    return Err(format!(
                        "Invalid TrustedVarEnv bound [{lo}, {hi}] for `{name}` (lo > hi)"
                    ));
                }
                if let Some(sid) = self.sym_lookup(name) {
                    let si = sid.0 as usize;
                    if !self.sym_reassigned[si] {
                        self.sym_var_bounds[si] = BoundSlot::some(lo, hi);
                    }
                }
            }
            for (buf, &min_len) in &e.slice_min_lens {
                if min_len < 0 {
                    return Err(format!(
                        "Invalid TrustedVarEnv slice_min_len {min_len} < 0 for `{buf}` (PW4-2)"
                    ));
                }
                if let Some(sid) = self.sym_lookup(buf) {
                    let si = sid.0 as usize;
                    if !self.sym_reassigned[si] {
                        self.sym_slice_min_len[si] = min_len;
                    }
                }
            }
            if !e.slice_len_vars.is_empty() && !e.var_lt_vars.is_empty() {
                let mut len_names: Vec<&str> = Vec::with_capacity(e.slice_len_vars.len());
                for (buf, len_var) in &e.slice_len_vars {
                    if e.reassigned_vars.contains(len_var.as_str()) {
                        continue;
                    }
                    if let Some(bsid) = self.sym_lookup(buf) {
                        if !self.sym_reassigned[bsid.0 as usize] {
                            let lid = match len_names.iter().position(|&x| x == len_var.as_str()) {
                                Some(p) => p as u32,
                                None => {
                                    let p = len_names.len() as u32;
                                    len_names.push(len_var.as_str());
                                    p
                                }
                            };
                            self.sym_slice_len_id[bsid.0 as usize] = lid;
                        }
                    }
                }
                if !len_names.is_empty() {
                    for (iv, lv) in &e.var_lt_vars {
                        if let Some(lid) = len_names.iter().position(|&x| x == lv.as_str()) {
                            if let Some(isid) = self.sym_lookup(iv) {
                                if !self.sym_reassigned[isid.0 as usize] {
                                    self.sym_var_lt_lens.push((isid, lid as u32));
                                }
                            }
                        }
                    }
                    self.sym_var_lt_lens.sort_unstable();
                }
            }
        }

        self.total_cache.clear();
        self.total_cache.resize(n, 0);
        self.derived_bounds.clear();
        self.derived_bounds.reserve(n);
        self.derived_slice_inbounds.clear();
        self.derived_slice_inbounds.reserve(n);

        let cold_rebuild = self.intern_slots.is_empty() && n > 0;
        if cold_rebuild {
            let cap = Self::table_cap_for(n);
            self.intern_slots.resize(cap, 0);
            self.intern_count = n;
        } else if n > 0 {
            let cap = self.intern_slots.len();
            if !cap.is_power_of_two() || self.intern_count != n || cap <= n {
                return Err(format!(
                    "ExprArena intern table desync/full REJECTED (PW4-1): intern_count={} != nodes.len()={n} (cap={cap})",
                    self.intern_count
                ));
            }
            self.seen_scratch.clear();
            self.seen_scratch.resize(n, false);
            let mut non_zero = 0usize;
            for &slot in &self.intern_slots {
                if slot == 0 {
                    continue;
                }
                let raw = slot & 0x00FF_FFFF;
                if raw == 0 {
                    return Err(format!(
                        "ExprArena intern bad slot 0x{slot:x} REJECTED (PW4-1)"
                    ));
                }
                let sidx = (raw - 1) as usize;
                if sidx >= n {
                    return Err(format!(
                        "ExprArena intern OOB pointer REJECTED (PW4-1): ExprId({sidx}) >= nodes.len() {n}"
                    ));
                }
                if self.seen_scratch[sidx] {
                    return Err(format!(
                        "ExprArena intern duplicate target ExprId({sidx}) REJECTED (PW4-1)"
                    ));
                }
                self.seen_scratch[sidx] = true;
                non_zero += 1;
            }
            if non_zero != n {
                return Err(format!(
                    "ExprArena intern table desync REJECTED (PW4-1): live_slots={non_zero} != nodes.len()={n}"
                ));
            }
        }

        let mask = self.intern_slots.len().wrapping_sub(1);
        let seed = self.hash_seed;

        for idx in 0..n {
            if let Err(e) = self.validate_node_at(&self.nodes[idx], idx) {
                if cold_rebuild {
                    self.intern_slots.clear();
                    self.intern_count = 0;
                }
                return Err(e);
            }

            let h = self.nodes[idx].fast_hash(seed);
            let fp = (h >> 56) as u32;
            let mut pos = (h as usize) & mask;
            if cold_rebuild {
                loop {
                    let slot = self.intern_slots[pos];
                    if slot == 0 {
                        self.intern_slots[pos] = Self::pack_slot(idx, h);
                        break;
                    }
                    if Self::slot_fp(slot) == fp
                        && self.nodes[Self::slot_idx(slot)] == self.nodes[idx]
                    {
                        self.intern_slots.clear();
                        self.intern_count = 0;
                        return Err(format!(
                            "Duplicate non-canonical node at idx {idx} REJECTED (PW4-1)"
                        ));
                    }
                    pos = (pos + 1) & mask;
                }
            } else {
                let mut found = false;
                loop {
                    let slot = self.intern_slots[pos];
                    if slot == 0 {
                        break;
                    }
                    if Self::slot_fp(slot) == fp {
                        let sidx = Self::slot_idx(slot);
                        if self.nodes[sidx] == self.nodes[idx] {
                            if sidx != idx {
                                return Err(format!(
                                    "ExprArena intern duplicate/poisoned node {idx} vs {sidx} REJECTED (PW4-1)"
                                ));
                            }
                            found = true;
                            break;
                        }
                    }
                    pos = (pos + 1) & mask;
                }
                if !found {
                    return Err(format!(
                        "ExprArena intern table poisoning REJECTED (PW4-1): intern[ExprId({idx})] unreachable/mismatched!"
                    ));
                }
            }

            let node = &self.nodes[idx];

            let mut proven = false;
            if let ExprOp::SliceRead { buf, idx: idx_eid } = node.op {
                let bsi = buf.0 as usize;
                if !self.sym_reassigned[bsi] {
                    let min_len = self.sym_slice_min_len[bsi];
                    if min_len >= 0 {
                        if let Some((lo, hi)) = self.derived_bounds[idx_eid.0 as usize].get() {
                            if lo >= 0 && hi < min_len {
                                proven = true;
                            }
                        }
                    }
                    if !proven {
                        let lid = self.sym_slice_len_id[bsi];
                        if lid != u32::MAX {
                            if let ExprOp::Var(iv_sym) = self.nodes[idx_eid.0 as usize].op {
                                if !self.sym_reassigned[iv_sym.0 as usize] {
                                    if let Some((lo, _)) =
                                        self.derived_bounds[idx_eid.0 as usize].get()
                                    {
                                        if lo >= 0
                                            && self
                                                .sym_var_lt_lens
                                                .binary_search(&(iv_sym, lid))
                                                .is_ok()
                                        {
                                            proven = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            self.derived_slice_inbounds.push(proven);

            let derived = if let ValueType::Int { signed, bits } = node.ty {
                let (wlo, whi) = ValueType::int_range(signed, bits)?;
                match &node.op {
                    ExprOp::ConstInt { lo, hi, .. } => {
                        let v = ExprOp::decode_i128(*lo, *hi);
                        BoundSlot::some(v, v)
                    }
                    ExprOp::Var(sym) => {
                        let si = sym.0 as usize;
                        if let Some((lo, hi)) = self.sym_var_bounds[si].get() {
                            if lo > hi || lo < wlo || hi > whi {
                                return Err(format!(
                                    "Invalid TrustedVarEnv bound [{lo}, {hi}] for `{}` ({:?})",
                                    self.id_to_sym[si], node.ty
                                ));
                            }
                            BoundSlot::some(lo, hi)
                        } else if !signed {
                            BoundSlot::some(0, whi)
                        } else {
                            BoundSlot::NONE
                        }
                    }
                    ExprOp::Add(a, b) => match (
                        self.derived_bounds[a.0 as usize].get(),
                        self.derived_bounds[b.0 as usize].get(),
                    ) {
                        (Some((la, ha)), Some((lb, hb))) => {
                            match (la.checked_add(lb), ha.checked_add(hb)) {
                                (Some(lo), Some(hi)) if lo >= wlo && hi <= whi => {
                                    BoundSlot::some(lo, hi)
                                }
                                _ => BoundSlot::NONE,
                            }
                        }
                        _ => BoundSlot::NONE,
                    },
                    ExprOp::Sub(a, b) => match (
                        self.derived_bounds[a.0 as usize].get(),
                        self.derived_bounds[b.0 as usize].get(),
                    ) {
                        (Some((la, ha)), Some((lb, hb))) => {
                            match (la.checked_sub(hb), ha.checked_sub(lb)) {
                                (Some(lo), Some(hi)) if lo >= wlo && hi <= whi => {
                                    BoundSlot::some(lo, hi)
                                }
                                _ => BoundSlot::NONE,
                            }
                        }
                        _ => BoundSlot::NONE,
                    },
                    ExprOp::Mul(a, b) => match (
                        self.derived_bounds[a.0 as usize].get(),
                        self.derived_bounds[b.0 as usize].get(),
                    ) {
                        (Some((la, ha)), Some((lb, hb))) => {
                            let prods = [
                                la.checked_mul(lb),
                                la.checked_mul(hb),
                                ha.checked_mul(lb),
                                ha.checked_mul(hb),
                            ];
                            if let [Some(p0), Some(p1), Some(p2), Some(p3)] = prods {
                                let lo = p0.min(p1).min(p2).min(p3);
                                let hi = p0.max(p1).max(p2).max(p3);
                                if lo >= wlo && hi <= whi {
                                    BoundSlot::some(lo, hi)
                                } else {
                                    BoundSlot::NONE
                                }
                            } else {
                                BoundSlot::NONE
                            }
                        }
                        _ => BoundSlot::NONE,
                    },
                    _ => BoundSlot::NONE,
                }
            } else {
                BoundSlot::NONE
            };
            self.derived_bounds.push(derived);
        }

        Ok(())
    }

    fn sync_cold_aux_vecs(&mut self) {
        let n = self.nodes.len();
        if self.total_cache.len() < n {
            self.total_cache.resize(n, 0);
        }
        if self.derived_bounds.len() < n {
            self.derived_bounds.resize(n, BoundSlot::NONE);
        }
        if self.derived_slice_inbounds.len() < n {
            self.derived_slice_inbounds.resize(n, false);
        }
    }

    pub fn intern_node(&mut self, node: ArenaExpr) -> Result<ExprId, String> {
        if self.intern_slots.is_empty() && !self.nodes.is_empty() {
            self.grow_intern_slots();
        }
        self.sync_cold_aux_vecs();
        if let Some(id) = self.intern_lookup(&node) {
            return Ok(id);
        }
        let next_idx = self.nodes.len();
        if next_idx >= MAX_ARENA_ITEMS {
            return Err("Arena exceeds 16M node cap".into());
        }
        self.validate_node_at(&node, next_idx)?;
        let id = ExprId(next_idx as u32);
        let hash = node.fast_hash(self.hash_seed);
        self.nodes.push(node);
        self.total_cache.push(0);
        self.derived_bounds.push(BoundSlot::NONE);
        self.derived_slice_inbounds.push(false);
        if (self.intern_count + 1) * 2 > self.intern_slots.len() {
            self.grow_intern_slots();
        } else {
            let mask = self.intern_slots.len() - 1;
            let mut pos = (hash as usize) & mask;
            while self.intern_slots[pos] != 0 {
                pos = (pos + 1) & mask;
            }
            self.intern_slots[pos] = Self::pack_slot(id.0 as usize, hash);
            self.intern_count += 1;
        }
        Ok(id)
    }

    pub fn push_raw_unvalidated(&mut self, node: ArenaExpr) -> ExprId {
        self.sync_cold_aux_vecs();
        let id = ExprId(self.nodes.len() as u32);
        self.nodes.push(node);
        self.total_cache.push(0);
        self.derived_bounds.push(BoundSlot::NONE);
        self.derived_slice_inbounds.push(false);
        id
    }

    #[inline(always)]
    pub fn get(&self, id: ExprId) -> Result<&ArenaExpr, String> {
        self.nodes
            .get(id.0 as usize)
            .ok_or_else(|| format!("Invalid ExprId {id:?}"))
    }

    pub fn var(&mut self, name: &str, ty: ValueType) -> ExprId {
        let s = self.sym(name);
        self.intern_node(ArenaExpr { op: ExprOp::Var(s), ty })
            .expect("valid var")
    }

    pub fn int_lit(&mut self, value: i128, signed: bool, bits: u16) -> ExprId {
        self.intern_node(ArenaExpr {
            op: ExprOp::const_int(value, signed, bits),
            ty: ValueType::Int { signed, bits },
        })
        .expect("valid int_lit")
    }

    pub fn f64_lit(&mut self, v: f64) -> ExprId {
        self.intern_node(ArenaExpr {
            op: ExprOp::ConstFloat { bits: v.to_bits(), width: 64 },
            ty: ValueType::Float(64),
        })
        .expect("valid f64_lit")
    }

    pub fn f32_lit(&mut self, v: f32) -> ExprId {
        self.intern_node(ArenaExpr {
            op: ExprOp::ConstFloat { bits: v.to_bits() as u64, width: 32 },
            ty: ValueType::Float(32),
        })
        .expect("valid f32_lit")
    }

    pub fn add(&mut self, a: ExprId, b: ExprId) -> Result<ExprId, String> {
        let ty = self.get(a)?.ty;
        self.intern_node(ArenaExpr { op: ExprOp::Add(a, b), ty })
    }

    pub fn sub(&mut self, a: ExprId, b: ExprId) -> Result<ExprId, String> {
        let ty = self.get(a)?.ty;
        self.intern_node(ArenaExpr { op: ExprOp::Sub(a, b), ty })
    }

    pub fn mul(&mut self, a: ExprId, b: ExprId) -> Result<ExprId, String> {
        let ty = self.get(a)?.ty;
        self.intern_node(ArenaExpr { op: ExprOp::Mul(a, b), ty })
    }

    pub fn div(&mut self, a: ExprId, b: ExprId) -> Result<ExprId, String> {
        let ty = self.get(a)?.ty;
        self.intern_node(ArenaExpr { op: ExprOp::Div(a, b), ty })
    }

    pub fn rem(&mut self, a: ExprId, b: ExprId) -> Result<ExprId, String> {
        let ty = self.get(a)?.ty;
        self.intern_node(ArenaExpr { op: ExprOp::Rem(a, b), ty })
    }

    pub fn fma(&mut self, a: ExprId, b: ExprId, c: ExprId) -> Result<ExprId, String> {
        let ty = self.get(a)?.ty;
        self.intern_node(ArenaExpr { op: ExprOp::Fma(a, b, c), ty })
    }

    pub fn matmul(&mut self, a: ExprId, b: ExprId) -> Result<ExprId, String> {
        let ty = self.get(a)?.ty;
        self.intern_node(ArenaExpr { op: ExprOp::MatMul(a, b), ty })
    }

    pub fn bias_add(&mut self, mm: ExprId, bias: ExprId) -> Result<ExprId, String> {
        let ty = self.get(mm)?.ty;
        self.intern_node(ArenaExpr { op: ExprOp::BiasAdd(mm, bias), ty })
    }

    pub fn max0(&mut self, a: ExprId) -> Result<ExprId, String> {
        let ty = self.get(a)?.ty;
        self.intern_node(ArenaExpr { op: ExprOp::MaxZero(a), ty })
    }

    pub fn slice_read(
        &mut self,
        buf: &str,
        idx: ExprId,
        elem_ty: ValueType,
    ) -> Result<ExprId, String> {
        let s = self.sym(buf);
        self.intern_node(ArenaExpr {
            op: ExprOp::SliceRead { buf: s, idx },
            ty: elem_ty,
        })
    }

    pub fn fused_mbr(
        &mut self,
        a: ExprId,
        b: ExprId,
        bias: ExprId,
        tile: Option<(u32, u32)>,
        shape_hint: Option<(usize, usize, usize)>,
        target: ExecutionTarget,
    ) -> Result<ExprId, String> {
        let ty = self.get(a)?.ty;
        self.intern_node(ArenaExpr {
            op: ExprOp::FusedMatMulBiasRelu(Box::new(FusedMbrData {
                a,
                b,
                bias,
                tile,
                shape_hint,
                target,
            })),
            ty,
        })
    }

    /// Iterative explicit-stack totality & purity verifier (zero recursion; survives 60k+ depth DAGs).
    /// `total_cache` states: 0 = unvisited, 1 = proven total+pure, 2 = failed, 3 = active on DFS stack.
    pub fn check_total_pure(&mut self, root: ExprId) -> Result<(), String> {
        self.sync_cold_aux_vecs();
        let root_idx = root.0 as usize;
        if root_idx >= self.nodes.len() {
            return Err(format!("ExprId {root:?} out of arena bounds"));
        }
        match self.total_cache[root_idx] {
            1 => return Ok(()),
            2 => {
                return Err(format!(
                    "Expr {root:?} previously failed totality/purity check"
                ));
            }
            _ => {}
        }

        let mut stack: Vec<(ExprId, bool)> = Vec::with_capacity(64);
        stack.push((root, false));

        let fail_cleanup = |cache: &mut [u8], stk: &[(ExprId, bool)], cur_idx: usize| {
            cache[cur_idx] = 2;
            for &(fid, exiting) in stk {
                if exiting {
                    let fidx = fid.0 as usize;
                    if fidx < cache.len() && cache[fidx] == 3 {
                        cache[fidx] = 0;
                    }
                }
            }
        };

        while let Some((id, exiting)) = stack.pop() {
            let idx = id.0 as usize;
            if idx >= self.nodes.len() {
                return Err(format!("ExprId {id:?} out of arena bounds"));
            }
            if !exiting {
                match self.total_cache[idx] {
                    1 => continue,
                    2 => {
                        fail_cleanup(&mut self.total_cache, &stack, idx);
                        return Err(format!(
                            "Expr {id:?} previously failed totality/purity check"
                        ));
                    }
                    3 => {
                        fail_cleanup(&mut self.total_cache, &stack, idx);
                        return Err(format!("Cyclic ExprId {id:?} in arena REJECTED"));
                    }
                    _ => {}
                }
                match &self.nodes[idx].op {
                    ExprOp::Var(_)
                    | ExprOp::ConstInt { .. }
                    | ExprOp::ConstFloat { .. }
                    | ExprOp::ConstBool(_) => {
                        self.total_cache[idx] = 1;
                    }
                    ExprOp::Opaque(s) => {
                        let s = *s;
                        let name = self.check_sym(s).unwrap_or("<invalid>").to_string();
                        fail_cleanup(&mut self.total_cache, &stack, idx);
                        return Err(format!(
                            "Opaque expr `{name}` has unknown effects/traps: not proven total/pure"
                        ));
                    }
                    ExprOp::RegionAlloc(r) => {
                        let r = *r;
                        let name = self.check_sym(r).unwrap_or("<invalid>").to_string();
                        fail_cleanup(&mut self.total_cache, &stack, idx);
                        return Err(format!(
                            "Effectful RegionAlloc({name}) cannot be erased or reordered"
                        ));
                    }
                    ExprOp::EcsStepSpec(_) | ExprOp::EcsBody(_) => {
                        fail_cleanup(&mut self.total_cache, &stack, idx);
                        return Err("Cannot erase/reorder kernel effect body".into());
                    }
                    ExprOp::Add(a, b)
                    | ExprOp::Sub(a, b)
                    | ExprOp::Mul(a, b)
                    | ExprOp::MatMul(a, b)
                    | ExprOp::BiasAdd(a, b)
                    | ExprOp::Shl(a, b)
                    | ExprOp::ShrU(a, b)
                    | ExprOp::Div(a, b)
                    | ExprOp::Rem(a, b) => {
                        let (a, b) = (*a, *b);
                        self.total_cache[idx] = 3;
                        stack.push((id, true));
                        stack.push((b, false));
                        stack.push((a, false));
                    }
                    ExprOp::Fma(a, b, c) => {
                        let (a, b, c) = (*a, *b, *c);
                        self.total_cache[idx] = 3;
                        stack.push((id, true));
                        stack.push((c, false));
                        stack.push((b, false));
                        stack.push((a, false));
                    }
                    ExprOp::FusedMatMulBiasRelu(d) => {
                        let (a, b, c) = (d.a, d.b, d.bias);
                        self.total_cache[idx] = 3;
                        stack.push((id, true));
                        stack.push((c, false));
                        stack.push((b, false));
                        stack.push((a, false));
                    }
                    ExprOp::MaxZero(a) => {
                        let a = *a;
                        self.total_cache[idx] = 3;
                        stack.push((id, true));
                        stack.push((a, false));
                    }
                    ExprOp::SliceRead { idx: idx_eid, .. } => {
                        let idx_eid = *idx_eid;
                        self.total_cache[idx] = 3;
                        stack.push((id, true));
                        stack.push((idx_eid, false));
                    }
                    ExprOp::Call(d) => {
                        let args: Vec<ExprId> = d.args.clone();
                        self.total_cache[idx] = 3;
                        stack.push((id, true));
                        for a in args.into_iter().rev() {
                            stack.push((a, false));
                        }
                    }
                }
            } else {
                let ty = self.nodes[idx].ty;
                let res: Result<(), String> = match &self.nodes[idx].op {
                    ExprOp::Shl(_, b) | ExprOp::ShrU(_, b) => {
                        let b = *b;
                        if let ValueType::Int { bits, .. } = ty {
                            match self.nodes.get(b.0 as usize).map(|n| &n.op) {
                                Some(ExprOp::ConstInt { lo, hi, .. }) => {
                                    let value = ExprOp::decode_i128(*lo, *hi);
                                    if value >= 0 && value < (bits as i128) {
                                        Ok(())
                                    } else {
                                        Err(format!("Shift by OOB count {value}"))
                                    }
                                }
                                _ => Err(format!("Shift by unproven/OOB count {b:?} may trap")),
                            }
                        } else {
                            Err("Shift on non-integer type".into())
                        }
                    }
                    ExprOp::Div(a, b) | ExprOp::Rem(a, b) => {
                        let (a, b) = (*a, *b);
                        match ty {
                            ValueType::Float(_) => Ok(()),
                            ValueType::Int { signed: false, .. } => {
                                match self.nodes.get(b.0 as usize).map(|n| &n.op) {
                                    Some(ExprOp::ConstInt { lo, hi, .. })
                                        if ExprOp::decode_i128(*lo, *hi) != 0 =>
                                    {
                                        Ok(())
                                    }
                                    _ => match self
                                        .derived_bounds
                                        .get(b.0 as usize)
                                        .and_then(|s| s.get())
                                    {
                                        Some((lo, _)) if lo > 0 => Ok(()),
                                        _ => Err(
                                            "Unsigned Div/Rem REJECTED: nonzero divisor unproven"
                                                .into(),
                                        ),
                                    },
                                }
                            }
                            ValueType::Int { signed: true, bits } => {
                                let (int_min, _) = ValueType::int_range(true, bits)?;
                                match self.nodes.get(b.0 as usize).map(|n| &n.op) {
                                    Some(ExprOp::ConstInt { lo, hi, .. }) => {
                                        let v = ExprOp::decode_i128(*lo, *hi);
                                        if v == 0 {
                                            Err(
                                                "Signed Div/Rem REJECTED: literal division by zero traps!"
                                                    .into(),
                                            )
                                        } else if v == -1 {
                                            match self
                                                .derived_bounds
                                                .get(a.0 as usize)
                                                .and_then(|s| s.get())
                                            {
                                                Some((lo, _)) if lo > int_min => Ok(()),
                                                _ => Err(format!(
                                                    "Signed Div/Rem by -1 REJECTED (E1): dividend not kernel-proven > INT_MIN ({int_min})"
                                                )),
                                            }
                                        } else {
                                            Ok(())
                                        }
                                    }
                                    _ => Err(
                                        "Signed Div/Rem REJECTED: divisor not proven nonzero & != -1"
                                            .into(),
                                    ),
                                }
                            }
                            _ => Err(format!("Div/Rem on unsupported type {ty:?}")),
                        }
                    }
                    ExprOp::SliceRead { buf, idx: idx_eid } => {
                        let (buf, idx_eid) = (*buf, *idx_eid);
                        if self.derived_slice_inbounds.get(idx).copied().unwrap_or(false) {
                            Ok(())
                        } else {
                            Err(format!(
                                "Unproven SliceRead({}[{idx_eid:?}]) may trap OOB REJECTED (PW4-2)",
                                self.check_sym(buf)?
                            ))
                        }
                    }
                    ExprOp::Call(d) => {
                        let name = d.name;
                        let effect_mask = d.effect_mask;
                        if !StrictEffectMask(effect_mask).is_reorderable_pure() {
                            Err(format!(
                                "Effectful/MEM_READ/trapping/unknown Call({}, effect_mask=0x{:04x}) REJECTED (PW5-EFFECT-1)",
                                self.check_sym(name)?,
                                effect_mask
                            ))
                        } else {
                            Ok(())
                        }
                    }
                    _ => Ok(()),
                };
                match res {
                    Ok(()) => self.total_cache[idx] = 1,
                    Err(e) => {
                        fail_cleanup(&mut self.total_cache, &stack, idx);
                        return Err(e);
                    }
                }
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn is_exact_pos_zero(&self, id: ExprId, expected_ty: ValueType) -> bool {
        let Some(n) = self.nodes.get(id.0 as usize) else {
            return false;
        };
        if n.ty != expected_ty {
            return false;
        }
        match n.op {
            ExprOp::ConstInt { lo: 0, hi: 0, .. } => true,
            ExprOp::ConstFloat { bits, width: 64 } => bits == 0.0f64.to_bits(),
            ExprOp::ConstFloat { bits, width: 32 } => bits == (0.0f32.to_bits() as u64),
            ExprOp::ConstFloat { bits, width: 16 } => bits == 0,
            _ => false,
        }
    }

    #[inline(always)]
    fn is_exact_one(&self, id: ExprId, expected_ty: ValueType) -> bool {
        let Some(n) = self.nodes.get(id.0 as usize) else {
            return false;
        };
        if n.ty != expected_ty {
            return false;
        }
        match n.op {
            ExprOp::ConstInt { lo: 1, hi: 0, .. } => true,
            ExprOp::ConstFloat { bits, width: 64 } => bits == 1.0f64.to_bits(),
            ExprOp::ConstFloat { bits, width: 32 } => bits == (1.0f32.to_bits() as u64),
            ExprOp::ConstFloat { bits, width: 16 } => bits == 0x3C00,
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn hash_expr_dag(
        &self,
        section_tag: &[u8],
        root: ExprId,
        h: &mut Sha256,
        visit_id: &mut [u32],
        next_vid: &mut u32,
        sym_seen: &mut [u32],
        next_sym_vid: &mut u32,
        stack: &mut Vec<ExprId>,
    ) {
        h.update_bytes_lp(section_tag);
        stack.clear();
        stack.push(root);

        while let Some(id) = stack.pop() {
            let idx = id.0 as usize;
            if idx >= self.nodes.len() {
                h.update_u8(0xFF);
                h.update_u32(id.0);
                continue;
            }
            if visit_id[idx] != u32::MAX {
                if h.len + 5 > SHA_BUF_CAP {
                    h.flush_full_blocks();
                }
                h.buf[h.len] = 0xFE;
                h.buf[h.len + 1..h.len + 5].copy_from_slice(&visit_id[idx].to_le_bytes());
                h.len += 5;
                h.total_bytes = h.total_bytes.wrapping_add(5);
                continue;
            }
            let vid = *next_vid;
            *next_vid += 1;
            visit_id[idx] = vid;
            let n = &self.nodes[idx];
            if h.len + 6 > SHA_BUF_CAP {
                h.flush_full_blocks();
            }
            let p = h.len;
            h.buf[p] = 0xFD;
            h.buf[p + 1..p + 5].copy_from_slice(&n.ty.packed_u32().to_le_bytes());
            h.len = p + 5;
            h.total_bytes = h.total_bytes.wrapping_add(5);
            let hash_sym = |s: SymId,
                            h: &mut Sha256,
                            sym_seen: &mut [u32],
                            next_sym_vid: &mut u32| {
                let si = s.0 as usize;
                if si < sym_seen.len() && sym_seen[si] != u32::MAX {
                    h.update_u8(0xF1);
                    h.update_u32(sym_seen[si]);
                } else {
                    let sv = *next_sym_vid;
                    *next_sym_vid += 1;
                    if si < sym_seen.len() {
                        sym_seen[si] = sv;
                    }
                    h.update_u8(0xF0);
                    h.update_u32(sv);
                    let name = self
                        .id_to_sym
                        .get(si)
                        .map(|x| x.as_str())
                        .unwrap_or("<invalid>");
                    h.update_u32(name.len() as u32);
                    h.update(name.as_bytes());
                }
            };
            match &n.op {
                ExprOp::Var(s) => {
                    h.update_u8(1);
                    hash_sym(*s, h, sym_seen, next_sym_vid);
                }
                ExprOp::Opaque(s) => {
                    h.update_u8(21);
                    hash_sym(*s, h, sym_seen, next_sym_vid);
                }
                ExprOp::ConstInt { lo, hi, signed, bits } => {
                    h.update_u8(2);
                    h.update_i128(ExprOp::decode_i128(*lo, *hi));
                    h.update_u8(*signed as u8);
                    h.update_u16(*bits);
                }
                ExprOp::ConstFloat { bits, width } => {
                    h.update_u8(3);
                    h.update_u64(*bits);
                    h.update_u16(*width);
                }
                ExprOp::ConstBool(b) => {
                    h.update_u8(4);
                    h.update_u8(*b as u8);
                }
                ExprOp::Add(a, b) => {
                    h.update_u8(5);
                    stack.push(*b);
                    stack.push(*a);
                }
                ExprOp::Sub(a, b) => {
                    h.update_u8(6);
                    stack.push(*b);
                    stack.push(*a);
                }
                ExprOp::Mul(a, b) => {
                    h.update_u8(7);
                    stack.push(*b);
                    stack.push(*a);
                }
                ExprOp::Div(a, b) => {
                    h.update_u8(8);
                    stack.push(*b);
                    stack.push(*a);
                }
                ExprOp::Rem(a, b) => {
                    h.update_u8(9);
                    stack.push(*b);
                    stack.push(*a);
                }
                ExprOp::Shl(a, b) => {
                    h.update_u8(10);
                    stack.push(*b);
                    stack.push(*a);
                }
                ExprOp::ShrU(a, b) => {
                    h.update_u8(11);
                    stack.push(*b);
                    stack.push(*a);
                }
                ExprOp::Fma(a, b, c) => {
                    h.update_u8(12);
                    stack.push(*c);
                    stack.push(*b);
                    stack.push(*a);
                }
                ExprOp::MatMul(a, b) => {
                    h.update_u8(13);
                    stack.push(*b);
                    stack.push(*a);
                }
                ExprOp::BiasAdd(mm, bias) => {
                    h.update_u8(22);
                    stack.push(*bias);
                    stack.push(*mm);
                }
                ExprOp::MaxZero(a) => {
                    h.update_u8(14);
                    stack.push(*a);
                }
                ExprOp::FusedMatMulBiasRelu(d) => {
                    h.update_u8(15);
                    h.update_u8(target_tag(d.target));
                    match d.tile {
                        None => h.update_u8(0),
                        Some((tm, tn)) => {
                            h.update_u8(1);
                            h.update_u32(tm);
                            h.update_u32(tn);
                        }
                    }
                    match d.shape_hint {
                        None => h.update_u8(0),
                        Some((m, n, k)) => {
                            h.update_u8(1);
                            h.update_u64(m as u64);
                            h.update_u64(n as u64);
                            h.update_u64(k as u64);
                        }
                    }
                    stack.push(d.bias);
                    stack.push(d.b);
                    stack.push(d.a);
                }
                ExprOp::SliceRead { buf, idx: idx_eid } => {
                    h.update_u8(16);
                    hash_sym(*buf, h, sym_seen, next_sym_vid);
                    h.update_u8(self.derived_slice_inbounds.get(idx).copied().unwrap_or(false) as u8);
                    stack.push(*idx_eid);
                }
                ExprOp::RegionAlloc(r) => {
                    h.update_u8(17);
                    hash_sym(*r, h, sym_seen, next_sym_vid);
                }
                ExprOp::Call(d) => {
                    h.update_u8(18);
                    hash_sym(d.name, h, sym_seen, next_sym_vid);
                    h.update_u16(d.effect_mask);
                    h.update_u32(d.args.len() as u32);
                    for &a in d.args.iter().rev() {
                        stack.push(a);
                    }
                }
                ExprOp::EcsStepSpec(d) => {
                    h.update_u8(19);
                    for s in [d.px, d.py, d.pz, d.vx, d.vy, d.vz, d.mass, d.energy] {
                        hash_sym(s, h, sym_seen, next_sym_vid);
                    }
                    stack.push(d.gravity);
                    stack.push(d.damping);
                    stack.push(d.dt);
                }
                ExprOp::EcsBody(d) => {
                    h.update_u8(20);
                    for x in [
                        d.e_rhs, d.vz_rhs, d.vy_rhs, d.vx_rhs, d.pz_rhs, d.py_rhs, d.px_rhs,
                    ] {
                        stack.push(x);
                    }
                }
            }
        }
        h.update_u8(0xFC);
    }
}

// ----------------------------------------------------------------------------
// 3b. Hardened Binary Wire Serializer & Cold Deserializer [PW6-WIRE-HARDEN]
// ----------------------------------------------------------------------------
pub fn serialize_arena_cold(arena: &ColdExprArena) -> Result<Vec<u8>, String> {
    if arena.id_to_sym.len() > MAX_ARENA_ITEMS || arena.nodes.len() > MAX_ARENA_ITEMS {
        return Err("Arena exceeds wire item cap".into());
    }
    let mut out = Vec::with_capacity(
        arena
            .nodes
            .len()
            .saturating_mul(16)
            .saturating_add(arena.id_to_sym.len().saturating_mul(12))
            .saturating_add(16),
    );
    out.extend_from_slice(&(arena.id_to_sym.len() as u32).to_le_bytes());
    for s in &arena.id_to_sym {
        let b = s.as_bytes();
        if b.len() > u16::MAX as usize {
            return Err(format!("Symbol `{s}` exceeds u16 wire length"));
        }
        out.extend_from_slice(&(b.len() as u16).to_le_bytes());
        out.extend_from_slice(b);
    }
    out.extend_from_slice(&(arena.nodes.len() as u32).to_le_bytes());
    for n in &arena.nodes {
        match n.ty {
            ValueType::Int { signed, bits } => {
                out.push(1);
                out.push(signed as u8);
                out.extend_from_slice(&bits.to_le_bytes());
            }
            ValueType::Float(w) => {
                out.push(2);
                out.extend_from_slice(&w.to_le_bytes());
            }
            ValueType::Bool => out.push(3),
            ValueType::Tensor { elem_bits, is_float, rank } => {
                out.push(4);
                out.extend_from_slice(&elem_bits.to_le_bytes());
                out.push(is_float as u8);
                out.push(rank);
            }
            ValueType::Unit => out.push(5),
            ValueType::Opaque => out.push(6),
        }
        match &n.op {
            ExprOp::Var(s) => {
                out.push(1);
                out.extend_from_slice(&s.0.to_le_bytes());
            }
            ExprOp::ConstInt { lo, hi, signed, bits } => {
                out.push(2);
                out.extend_from_slice(&lo.to_le_bytes());
                out.extend_from_slice(&hi.to_le_bytes());
                out.push(*signed as u8);
                out.extend_from_slice(&bits.to_le_bytes());
            }
            ExprOp::ConstFloat { bits, width } => {
                out.push(3);
                out.extend_from_slice(&bits.to_le_bytes());
                out.extend_from_slice(&width.to_le_bytes());
            }
            ExprOp::ConstBool(b) => {
                out.push(4);
                out.push(*b as u8);
            }
            ExprOp::Add(a, b) => {
                out.push(5);
                out.extend_from_slice(&a.0.to_le_bytes());
                out.extend_from_slice(&b.0.to_le_bytes());
            }
            ExprOp::Sub(a, b) => {
                out.push(6);
                out.extend_from_slice(&a.0.to_le_bytes());
                out.extend_from_slice(&b.0.to_le_bytes());
            }
            ExprOp::Mul(a, b) => {
                out.push(7);
                out.extend_from_slice(&a.0.to_le_bytes());
                out.extend_from_slice(&b.0.to_le_bytes());
            }
            ExprOp::Div(a, b) => {
                out.push(8);
                out.extend_from_slice(&a.0.to_le_bytes());
                out.extend_from_slice(&b.0.to_le_bytes());
            }
            ExprOp::Rem(a, b) => {
                out.push(9);
                out.extend_from_slice(&a.0.to_le_bytes());
                out.extend_from_slice(&b.0.to_le_bytes());
            }
            ExprOp::Shl(a, b) => {
                out.push(10);
                out.extend_from_slice(&a.0.to_le_bytes());
                out.extend_from_slice(&b.0.to_le_bytes());
            }
            ExprOp::ShrU(a, b) => {
                out.push(11);
                out.extend_from_slice(&a.0.to_le_bytes());
                out.extend_from_slice(&b.0.to_le_bytes());
            }
            ExprOp::Fma(a, b, c) => {
                out.push(12);
                out.extend_from_slice(&a.0.to_le_bytes());
                out.extend_from_slice(&b.0.to_le_bytes());
                out.extend_from_slice(&c.0.to_le_bytes());
            }
            ExprOp::MatMul(a, b) => {
                out.push(13);
                out.extend_from_slice(&a.0.to_le_bytes());
                out.extend_from_slice(&b.0.to_le_bytes());
            }
            ExprOp::MaxZero(a) => {
                out.push(14);
                out.extend_from_slice(&a.0.to_le_bytes());
            }
            ExprOp::FusedMatMulBiasRelu(d) => {
                out.push(15);
                out.extend_from_slice(&d.a.0.to_le_bytes());
                out.extend_from_slice(&d.b.0.to_le_bytes());
                out.extend_from_slice(&d.bias.0.to_le_bytes());
                out.push(target_tag(d.target));
                match d.tile {
                    None => out.push(0),
                    Some((tm, tn)) => {
                        out.push(1);
                        out.extend_from_slice(&tm.to_le_bytes());
                        out.extend_from_slice(&tn.to_le_bytes());
                    }
                }
                match d.shape_hint {
                    None => out.push(0),
                    Some((m, n, k)) => {
                        out.push(1);
                        out.extend_from_slice(&(m as u64).to_le_bytes());
                        out.extend_from_slice(&(n as u64).to_le_bytes());
                        out.extend_from_slice(&(k as u64).to_le_bytes());
                    }
                }
            }
            ExprOp::SliceRead { buf, idx } => {
                out.push(16);
                out.extend_from_slice(&buf.0.to_le_bytes());
                out.extend_from_slice(&idx.0.to_le_bytes());
            }
            ExprOp::RegionAlloc(r) => {
                out.push(17);
                out.extend_from_slice(&r.0.to_le_bytes());
            }
            ExprOp::Call(d) => {
                out.push(18);
                out.extend_from_slice(&d.name.0.to_le_bytes());
                out.extend_from_slice(&d.effect_mask.to_le_bytes());
                out.extend_from_slice(&(d.args.len() as u32).to_le_bytes());
                for &a in &d.args {
                    out.extend_from_slice(&a.0.to_le_bytes());
                }
            }
            ExprOp::EcsStepSpec(d) => {
                out.push(19);
                for s in [d.px, d.py, d.pz, d.vx, d.vy, d.vz, d.mass, d.energy] {
                    out.extend_from_slice(&s.0.to_le_bytes());
                }
                for e in [d.dt, d.damping, d.gravity] {
                    out.extend_from_slice(&e.0.to_le_bytes());
                }
            }
            ExprOp::EcsBody(d) => {
                out.push(20);
                for e in [
                    d.px_rhs, d.py_rhs, d.pz_rhs, d.vx_rhs, d.vy_rhs, d.vz_rhs, d.e_rhs,
                ] {
                    out.extend_from_slice(&e.0.to_le_bytes());
                }
            }
            ExprOp::Opaque(s) => {
                out.push(21);
                out.extend_from_slice(&s.0.to_le_bytes());
            }
            ExprOp::BiasAdd(mm, bias) => {
                out.push(22);
                out.extend_from_slice(&mm.0.to_le_bytes());
                out.extend_from_slice(&bias.0.to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// [PW6-WIRE-HARDEN] Cold wire deserializer with strict OOM-safe bounded pre-allocation,
/// checked slice arithmetic, strict `0|1` boolean tags, and trailing-byte rejection.
pub fn deserialize_arena_cold(bytes: &[u8], seed: u64) -> Result<ColdExprArena, String> {
    let mut cur = 0usize;
    let rd_u8 = |c: &mut usize| -> Result<u8, String> {
        let v = *bytes.get(*c).ok_or("EOF u8")?;
        *c += 1;
        Ok(v)
    };
    let rd_bool = |c: &mut usize| -> Result<bool, String> {
        match rd_u8(c)? {
            0 => Ok(false),
            1 => Ok(true),
            b => Err(format!("invalid bool byte 0x{b:02x} (PW6-WIRE-HARDEN)")),
        }
    };
    let rd_u16 = |c: &mut usize| -> Result<u16, String> {
        let end = c.checked_add(2).ok_or("offset overflow u16")?;
        let s = bytes.get(*c..end).ok_or("EOF u16")?;
        *c = end;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    };
    let rd_u32 = |c: &mut usize| -> Result<u32, String> {
        let end = c.checked_add(4).ok_or("offset overflow u32")?;
        let s = bytes.get(*c..end).ok_or("EOF u32")?;
        *c = end;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    let rd_u64 = |c: &mut usize| -> Result<u64, String> {
        let end = c.checked_add(8).ok_or("offset overflow u64")?;
        let s = bytes.get(*c..end).ok_or("EOF u64")?;
        *c = end;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    };

    let ns = rd_u32(&mut cur)? as usize;
    let rem_sym_bytes = bytes.len().saturating_sub(cur);
    if ns > MAX_ARENA_ITEMS || ns > rem_sym_bytes / 2 {
        return Err(format!(
            "wire symbol count {ns} exceeds bounded capacity (remaining={rem_sym_bytes}B) REJECTED (PW6-WIRE-HARDEN)"
        ));
    }
    let mut id_to_sym = Vec::with_capacity(ns);
    for _ in 0..ns {
        let slen = rd_u16(&mut cur)? as usize;
        let end = cur.checked_add(slen).ok_or("offset overflow sym")?;
        let sb = bytes.get(cur..end).ok_or("EOF sym")?;
        cur = end;
        let s = std::str::from_utf8(sb).map_err(|_| "invalid UTF-8 sym")?;
        id_to_sym.push(s.to_owned());
    }

    let nn = rd_u32(&mut cur)? as usize;
    let rem_node_bytes = bytes.len().saturating_sub(cur);
    if nn > MAX_ARENA_ITEMS || nn > rem_node_bytes / 2 {
        return Err(format!(
            "wire node count {nn} exceeds bounded capacity (remaining={rem_node_bytes}B) REJECTED (PW6-WIRE-HARDEN)"
        ));
    }
    let mut nodes = Vec::with_capacity(nn);
    for _ in 0..nn {
        let ty = match rd_u8(&mut cur)? {
            1 => {
                let signed = rd_bool(&mut cur)?;
                let bits = rd_u16(&mut cur)?;
                ValueType::Int { signed, bits }
            }
            2 => ValueType::Float(rd_u16(&mut cur)?),
            3 => ValueType::Bool,
            4 => {
                let elem_bits = rd_u16(&mut cur)?;
                let is_float = rd_bool(&mut cur)?;
                let rank = rd_u8(&mut cur)?;
                ValueType::Tensor { elem_bits, is_float, rank }
            }
            5 => ValueType::Unit,
            6 => ValueType::Opaque,
            t => return Err(format!("bad ty tag {t}")),
        };
        let op = match rd_u8(&mut cur)? {
            1 => ExprOp::Var(SymId(rd_u32(&mut cur)?)),
            2 => {
                let lo = rd_u64(&mut cur)?;
                let hi = rd_u64(&mut cur)? as i64;
                let signed = rd_bool(&mut cur)?;
                let bits = rd_u16(&mut cur)?;
                ExprOp::ConstInt { lo, hi, signed, bits }
            }
            3 => {
                let bits = rd_u64(&mut cur)?;
                let width = rd_u16(&mut cur)?;
                ExprOp::ConstFloat { bits, width }
            }
            4 => ExprOp::ConstBool(rd_bool(&mut cur)?),
            5 => ExprOp::Add(ExprId(rd_u32(&mut cur)?), ExprId(rd_u32(&mut cur)?)),
            6 => ExprOp::Sub(ExprId(rd_u32(&mut cur)?), ExprId(rd_u32(&mut cur)?)),
            7 => ExprOp::Mul(ExprId(rd_u32(&mut cur)?), ExprId(rd_u32(&mut cur)?)),
            8 => ExprOp::Div(ExprId(rd_u32(&mut cur)?), ExprId(rd_u32(&mut cur)?)),
            9 => ExprOp::Rem(ExprId(rd_u32(&mut cur)?), ExprId(rd_u32(&mut cur)?)),
            10 => ExprOp::Shl(ExprId(rd_u32(&mut cur)?), ExprId(rd_u32(&mut cur)?)),
            11 => ExprOp::ShrU(ExprId(rd_u32(&mut cur)?), ExprId(rd_u32(&mut cur)?)),
            12 => ExprOp::Fma(
                ExprId(rd_u32(&mut cur)?),
                ExprId(rd_u32(&mut cur)?),
                ExprId(rd_u32(&mut cur)?),
            ),
            13 => ExprOp::MatMul(ExprId(rd_u32(&mut cur)?), ExprId(rd_u32(&mut cur)?)),
            14 => ExprOp::MaxZero(ExprId(rd_u32(&mut cur)?)),
            15 => {
                let a = ExprId(rd_u32(&mut cur)?);
                let b = ExprId(rd_u32(&mut cur)?);
                let bias = ExprId(rd_u32(&mut cur)?);
                let target = target_from_tag(rd_u8(&mut cur)?)?;
                let tile = if rd_bool(&mut cur)? {
                    Some((rd_u32(&mut cur)?, rd_u32(&mut cur)?))
                } else {
                    None
                };
                let shape_hint = if rd_bool(&mut cur)? {
                    Some((
                        rd_u64(&mut cur)? as usize,
                        rd_u64(&mut cur)? as usize,
                        rd_u64(&mut cur)? as usize,
                    ))
                } else {
                    None
                };
                ExprOp::FusedMatMulBiasRelu(Box::new(FusedMbrData {
                    a,
                    b,
                    bias,
                    tile,
                    shape_hint,
                    target,
                }))
            }
            16 => ExprOp::SliceRead {
                buf: SymId(rd_u32(&mut cur)?),
                idx: ExprId(rd_u32(&mut cur)?),
            },
            17 => ExprOp::RegionAlloc(SymId(rd_u32(&mut cur)?)),
            18 => {
                let name = SymId(rd_u32(&mut cur)?);
                let effect_mask = rd_u16(&mut cur)?;
                let nargs = rd_u32(&mut cur)? as usize;
                let rem_args = bytes.len().saturating_sub(cur);
                if nargs > MAX_ARENA_ITEMS || nargs > rem_args / 4 {
                    return Err(format!(
                        "wire call arg count {nargs} exceeds bounded capacity REJECTED (PW6-WIRE-HARDEN)"
                    ));
                }
                let mut args = Vec::with_capacity(nargs);
                for _ in 0..nargs {
                    args.push(ExprId(rd_u32(&mut cur)?));
                }
                ExprOp::Call(Box::new(CallData { name, effect_mask, args }))
            }
            19 => ExprOp::EcsStepSpec(Box::new(EcsStepSpecData {
                px: SymId(rd_u32(&mut cur)?),
                py: SymId(rd_u32(&mut cur)?),
                pz: SymId(rd_u32(&mut cur)?),
                vx: SymId(rd_u32(&mut cur)?),
                vy: SymId(rd_u32(&mut cur)?),
                vz: SymId(rd_u32(&mut cur)?),
                mass: SymId(rd_u32(&mut cur)?),
                energy: SymId(rd_u32(&mut cur)?),
                dt: ExprId(rd_u32(&mut cur)?),
                damping: ExprId(rd_u32(&mut cur)?),
                gravity: ExprId(rd_u32(&mut cur)?),
            })),
            20 => ExprOp::EcsBody(Box::new(EcsBodyData {
                px_rhs: ExprId(rd_u32(&mut cur)?),
                py_rhs: ExprId(rd_u32(&mut cur)?),
                pz_rhs: ExprId(rd_u32(&mut cur)?),
                vx_rhs: ExprId(rd_u32(&mut cur)?),
                vy_rhs: ExprId(rd_u32(&mut cur)?),
                vz_rhs: ExprId(rd_u32(&mut cur)?),
                e_rhs: ExprId(rd_u32(&mut cur)?),
            })),
            21 => ExprOp::Opaque(SymId(rd_u32(&mut cur)?)),
            22 => ExprOp::BiasAdd(ExprId(rd_u32(&mut cur)?), ExprId(rd_u32(&mut cur)?)),
            t => return Err(format!("bad op tag {t}")),
        };
        nodes.push(ArenaExpr { op, ty });
    }

    if cur != bytes.len() {
        return Err(format!(
            "wire payload has {} trailing garbage bytes REJECTED (PW6-WIRE-HARDEN)",
            bytes.len() - cur
        ));
    }

    Ok(ColdExprArena::from_cold_parts(nodes, id_to_sym, seed))
}

// ----------------------------------------------------------------------------
// 4. Flat Topological Proof DAG Arena
// ----------------------------------------------------------------------------
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RuleId {
    AddComm,
    MulComm,
    AddAssoc,
    MulAssoc,
    AddZero,
    SubZero,
    ShiftZero,
    MulOne,
    MulZeroTotal,
    SubSelfTotal,
    MulPow2ToShl,
    UDivPow2ToShr,
    FmaContract,
    FuseMatMulBiasRelu,
    LowerEcsStepExact,
}

#[derive(Clone, Copy, Debug)]
pub enum CongOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    MatMul,
    BiasAdd,
    MaxZero,
    Fma,
}

#[derive(Clone, Copy, Debug)]
pub enum ProofNode {
    Refl(ExprId),
    Axiom {
        rule: RuleId,
        lhs: ExprId,
        rhs: ExprId,
    },
    Sym(ProofId),
    Trans(ProofId, ProofId),
    CongUnary(CongOp, ProofId),
    CongBin(CongOp, ProofId, ProofId),
    CongTernaryFma(ProofId, ProofId, ProofId),
    CongFusedMbr {
        pa: ProofId,
        pb: ProofId,
        pbias: ProofId,
        tile: Option<(u32, u32)>,
        shape_hint: Option<(usize, usize, usize)>,
        target: ExecutionTarget,
    },
}

#[derive(Default)]
pub struct ProofArena {
    pub steps: Vec<ProofNode>,
}

impl ProofArena {
    pub fn new() -> Self {
        Self { steps: Vec::new() }
    }

    pub fn push(&mut self, n: ProofNode) -> ProofId {
        let id = ProofId(self.steps.len() as u32);
        self.steps.push(n);
        id
    }
}

fn require_fp(actual: FpContract, needed: FpContract, rule: RuleId) -> Result<(), String> {
    if actual < needed {
        Err(format!(
            "FP-Contract violation: {rule:?} requires {needed:?}, contract is {actual:?}"
        ))
    } else {
        Ok(())
    }
}

fn verify_axiom_arena(
    arena: &mut ColdExprArena,
    rule: RuleId,
    lhs: ExprId,
    rhs: ExprId,
    contract: FpContract,
) -> Result<(), String> {
    let lty = arena.get(lhs)?.ty;
    let rty = arena.get(rhs)?.ty;
    if lty != rty && !matches!(rule, RuleId::LowerEcsStepExact) {
        return Err(format!(
            "Type mismatch in {rule:?}: lhs={lty:?} vs rhs={rty:?}"
        ));
    }
    let ty = lty;
    if matches!(ty, ValueType::Opaque) {
        return Err(format!(
            "Algebraic axiom {rule:?} REJECTED on ValueType::Opaque!"
        ));
    }
    match rule {
        RuleId::AddComm => {
            if ty.is_float_like() {
                require_fp(contract, FpContract::ParReduce, rule)?;
            }
            match (&arena.get(lhs)?.op, &arena.get(rhs)?.op) {
                (&ExprOp::Add(a, b), &ExprOp::Add(b2, a2)) if a == a2 && b == b2 => {
                    arena
                        .check_total_pure(a)
                        .map_err(|e| format!("AddComm LHS REJECTED: {e}"))?;
                    arena
                        .check_total_pure(b)
                        .map_err(|e| format!("AddComm RHS REJECTED: {e}"))?;
                    Ok(())
                }
                _ => Err("AddComm pattern mismatch".into()),
            }
        }
        RuleId::MulComm => {
            if ty.is_float_like() {
                require_fp(contract, FpContract::ParReduce, rule)?;
            }
            match (&arena.get(lhs)?.op, &arena.get(rhs)?.op) {
                (&ExprOp::Mul(a, b), &ExprOp::Mul(b2, a2)) if a == a2 && b == b2 => {
                    arena
                        .check_total_pure(a)
                        .map_err(|e| format!("MulComm LHS REJECTED: {e}"))?;
                    arena
                        .check_total_pure(b)
                        .map_err(|e| format!("MulComm RHS REJECTED: {e}"))?;
                    Ok(())
                }
                _ => Err("MulComm pattern mismatch".into()),
            }
        }
        RuleId::AddAssoc => {
            if ty.is_float_like() {
                require_fp(contract, FpContract::ParReduce, rule)?;
            }
            match (&arena.get(lhs)?.op, &arena.get(rhs)?.op) {
                (&ExprOp::Add(ab, c), &ExprOp::Add(a2, bc)) => {
                    match (&arena.get(ab)?.op, &arena.get(bc)?.op) {
                        (&ExprOp::Add(a, b), &ExprOp::Add(b2, c2))
                            if a == a2 && b == b2 && c == c2 =>
                        {
                            arena
                                .check_total_pure(a)
                                .map_err(|e| format!("AddAssoc(a) REJECTED: {e}"))?;
                            arena
                                .check_total_pure(b)
                                .map_err(|e| format!("AddAssoc(b) REJECTED: {e}"))?;
                            arena
                                .check_total_pure(c)
                                .map_err(|e| format!("AddAssoc(c) REJECTED: {e}"))?;
                            Ok(())
                        }
                        _ => Err("AddAssoc pattern mismatch".into()),
                    }
                }
                _ => Err("AddAssoc pattern mismatch".into()),
            }
        }
        RuleId::MulAssoc => {
            if ty.is_float_like() {
                require_fp(contract, FpContract::ParReduce, rule)?;
            }
            match (&arena.get(lhs)?.op, &arena.get(rhs)?.op) {
                (&ExprOp::Mul(ab, c), &ExprOp::Mul(a2, bc)) => {
                    match (&arena.get(ab)?.op, &arena.get(bc)?.op) {
                        (&ExprOp::Mul(a, b), &ExprOp::Mul(b2, c2))
                            if a == a2 && b == b2 && c == c2 =>
                        {
                            arena
                                .check_total_pure(a)
                                .map_err(|e| format!("MulAssoc(a) REJECTED: {e}"))?;
                            arena
                                .check_total_pure(b)
                                .map_err(|e| format!("MulAssoc(b) REJECTED: {e}"))?;
                            arena
                                .check_total_pure(c)
                                .map_err(|e| format!("MulAssoc(c) REJECTED: {e}"))?;
                            Ok(())
                        }
                        _ => Err("MulAssoc pattern mismatch".into()),
                    }
                }
                _ => Err("MulAssoc pattern mismatch".into()),
            }
        }
        RuleId::AddZero => {
            if ty.is_float_like() {
                require_fp(contract, FpContract::FastMath, rule)?;
            }
            match arena.get(lhs)?.op {
                ExprOp::Add(a, z) if a == rhs && arena.is_exact_pos_zero(z, ty) => Ok(()),
                ExprOp::Add(z, a) if a == rhs && arena.is_exact_pos_zero(z, ty) => Ok(()),
                _ => Err("AddZero pattern mismatch".into()),
            }
        }
        RuleId::SubZero => {
            if ty.is_float_like() {
                require_fp(contract, FpContract::FastMath, rule)?;
            }
            match arena.get(lhs)?.op {
                ExprOp::Sub(a, z) if a == rhs && arena.is_exact_pos_zero(z, ty) => Ok(()),
                _ => Err("SubZero pattern mismatch".into()),
            }
        }
        RuleId::ShiftZero => {
            if !ty.is_int() {
                return Err("ShiftZero int only".into());
            }
            match arena.get(lhs)?.op {
                ExprOp::Shl(a, z) | ExprOp::ShrU(a, z)
                    if a == rhs && arena.is_exact_pos_zero(z, ty) =>
                {
                    Ok(())
                }
                _ => Err("ShiftZero pattern mismatch".into()),
            }
        }
        RuleId::MulOne => {
            if ty.is_float_like() {
                require_fp(contract, FpContract::FastMath, rule)?;
            }
            match arena.get(lhs)?.op {
                ExprOp::Mul(a, o) if a == rhs && arena.is_exact_one(o, ty) => Ok(()),
                ExprOp::Mul(o, a) if a == rhs && arena.is_exact_one(o, ty) => Ok(()),
                _ => Err("MulOne pattern mismatch".into()),
            }
        }
        RuleId::MulZeroTotal => {
            if ty.is_float_like() {
                require_fp(contract, FpContract::FastMath, rule)?;
            }
            match arena.get(lhs)?.op {
                ExprOp::Mul(a, z)
                    if arena.is_exact_pos_zero(z, ty) && arena.is_exact_pos_zero(rhs, ty) =>
                {
                    arena.check_total_pure(a)
                }
                ExprOp::Mul(z, a)
                    if arena.is_exact_pos_zero(z, ty) && arena.is_exact_pos_zero(rhs, ty) =>
                {
                    arena.check_total_pure(a)
                }
                _ => Err("MulZeroTotal pattern mismatch".into()),
            }
        }
        RuleId::SubSelfTotal => {
            if ty.is_float_like() {
                require_fp(contract, FpContract::FastMath, rule)?;
            }
            match arena.get(lhs)?.op {
                ExprOp::Sub(a, b) if a == b && arena.is_exact_pos_zero(rhs, ty) => {
                    arena.check_total_pure(a)
                }
                _ => Err("SubSelfTotal pattern mismatch".into()),
            }
        }
        RuleId::MulPow2ToShl => {
            let bits = match ty {
                ValueType::Int { bits, .. } => bits,
                _ => return Err("MulPow2ToShl int only".into()),
            };
            match (&arena.get(lhs)?.op, &arena.get(rhs)?.op) {
                (&ExprOp::Mul(x, y), &ExprOp::Shl(a2, sh)) if x == a2 || y == a2 => {
                    let k = if x == a2 { y } else { x };
                    match (&arena.get(k)?.op, &arena.get(sh)?.op) {
                        (
                            &ExprOp::ConstInt { lo: klo, hi: khi, .. },
                            &ExprOp::ConstInt { lo: slo, hi: shi, .. },
                        ) => {
                            let kv = ExprOp::decode_i128(klo, khi);
                            let sv = ExprOp::decode_i128(slo, shi);
                            if sv >= 0 && sv < (bits as i128) && kv == (1i128 << (sv as u32)) {
                                Ok(())
                            } else {
                                Err("MulPow2ToShl power-of-2 mismatch".into())
                            }
                        }
                        _ => Err("MulPow2ToShl power-of-2 mismatch".into()),
                    }
                }
                _ => Err("MulPow2ToShl pattern mismatch".into()),
            }
        }
        RuleId::UDivPow2ToShr => {
            let bits = match ty {
                ValueType::Int { signed: false, bits } => bits,
                _ => {
                    return Err(
                        "UDivPow2ToShr REJECTED: only sound on UNSIGNED integers!".into(),
                    );
                }
            };
            match (&arena.get(lhs)?.op, &arena.get(rhs)?.op) {
                (&ExprOp::Div(a, k), &ExprOp::ShrU(a2, sh)) if a == a2 => {
                    match (&arena.get(k)?.op, &arena.get(sh)?.op) {
                        (
                            &ExprOp::ConstInt { lo: klo, hi: khi, .. },
                            &ExprOp::ConstInt { lo: slo, hi: shi, .. },
                        ) => {
                            let kv = ExprOp::decode_i128(klo, khi);
                            let sv = ExprOp::decode_i128(slo, shi);
                            if sv >= 0 && sv < (bits as i128) && kv == (1i128 << (sv as u32)) {
                                Ok(())
                            } else {
                                Err("UDivPow2ToShr power-of-2 mismatch".into())
                            }
                        }
                        _ => Err("UDivPow2ToShr power-of-2 mismatch".into()),
                    }
                }
                _ => Err("UDivPow2ToShr pattern mismatch".into()),
            }
        }
        RuleId::FmaContract => {
            if !ty.is_float_like() {
                return Err("FmaContract requires float type".into());
            }
            require_fp(contract, FpContract::ContractFma, rule)?;
            match (&arena.get(lhs)?.op, &arena.get(rhs)?.op) {
                (&ExprOp::Add(x, y), &ExprOp::Fma(a2, b2, c2)) => {
                    if let ExprOp::Mul(a, b) = arena.get(x)?.op {
                        if a == a2 && b == b2 && y == c2 {
                            arena.check_total_pure(a)?;
                            arena.check_total_pure(b)?;
                            arena.check_total_pure(y)?;
                            return Ok(());
                        }
                    }
                    if let ExprOp::Mul(a, b) = arena.get(y)?.op {
                        if a == a2 && b == b2 && x == c2 {
                            arena.check_total_pure(x)?;
                            arena.check_total_pure(a)?;
                            arena.check_total_pure(b)?;
                            return Ok(());
                        }
                    }
                    Err("FmaContract pattern mismatch".into())
                }
                _ => Err("FmaContract pattern mismatch".into()),
            }
        }
        RuleId::FuseMatMulBiasRelu => {
            require_fp(contract, FpContract::FastMath, rule)?;
            let (inner, a2, b2, bias2) = match (&arena.get(lhs)?.op, &arena.get(rhs)?.op) {
                (&ExprOp::MaxZero(inner), ExprOp::FusedMatMulBiasRelu(d)) => {
                    (inner, d.a, d.b, d.bias)
                }
                _ => return Err("FuseMatMulBiasRelu pattern mismatch".into()),
            };
            let check_pair = |arena: &mut ColdExprArena, mm: ExprId, bias: ExprId| -> Result<(), String> {
                match arena.get(mm)?.op {
                    ExprOp::MatMul(a, b) if a == a2 && b == b2 && bias == bias2 => {
                        arena.check_total_pure(a)?;
                        arena.check_total_pure(b)?;
                        arena.check_total_pure(bias)?;
                        Ok(())
                    }
                    _ => Err("FuseMatMulBiasRelu REJECTED: inner operand is not matching MatMul".into()),
                }
            };
            match arena.get(inner)?.op {
                ExprOp::BiasAdd(mm, bias) => check_pair(arena, mm, bias),
                ExprOp::Add(x, y) => {
                    if check_pair(arena, x, y).is_ok() {
                        Ok(())
                    } else {
                        check_pair(arena, y, x)
                    }
                }
                _ => Err(
                    "FuseMatMulBiasRelu REJECTED: expected MaxZero(BiasAdd/Add(MatMul, bias))"
                        .into(),
                ),
            }
        }
        RuleId::LowerEcsStepExact => {
            require_fp(contract, FpContract::FastMath, rule)?;
            let (body, spec) = match (&arena.get(lhs)?.op, &arena.get(rhs)?.op) {
                (ExprOp::EcsBody(b), ExprOp::EcsStepSpec(s)) => (b.clone(), s.clone()),
                _ => return Err("LowerEcsStepExact pattern mismatch".into()),
            };
            arena.check_ecs_buffers_disjoint([
                spec.px, spec.py, spec.pz, spec.vx, spec.vy, spec.vz, spec.mass, spec.energy,
            ])?;
            let f32t = ValueType::Float(32);
            if arena.get(spec.dt)?.ty != f32t
                || arena.get(spec.damping)?.ty != f32t
                || arena.get(spec.gravity)?.ty != f32t
            {
                return Err(
                    "LowerEcsStepExact REJECTED: dt/damping/gravity must all be f32!".into(),
                );
            }
            arena.check_total_pure(spec.dt)?;
            arena.check_total_pure(spec.damping)?;
            arena.check_total_pure(spec.gravity)?;

            let v_px = arena.intern_node(ArenaExpr { op: ExprOp::Var(spec.px), ty: f32t })?;
            let v_py = arena.intern_node(ArenaExpr { op: ExprOp::Var(spec.py), ty: f32t })?;
            let v_pz = arena.intern_node(ArenaExpr { op: ExprOp::Var(spec.pz), ty: f32t })?;
            let v_vx = arena.intern_node(ArenaExpr { op: ExprOp::Var(spec.vx), ty: f32t })?;
            let v_vy = arena.intern_node(ArenaExpr { op: ExprOp::Var(spec.vy), ty: f32t })?;
            let v_vz = arena.intern_node(ArenaExpr { op: ExprOp::Var(spec.vz), ty: f32t })?;
            let v_m = arena.intern_node(ArenaExpr { op: ExprOp::Var(spec.mass), ty: f32t })?;
            let exp_vx = arena.mul(v_vx, spec.damping)?;
            let g_dt = arena.mul(spec.gravity, spec.dt)?;
            let vy_g = arena.add(v_vy, g_dt)?;
            let exp_vy = arena.mul(vy_g, spec.damping)?;
            let exp_vz = arena.mul(v_vz, spec.damping)?;
            let vx_dt = arena.mul(exp_vx, spec.dt)?;
            let vy_dt = arena.mul(exp_vy, spec.dt)?;
            let vz_dt = arena.mul(exp_vz, spec.dt)?;
            let exp_px = arena.add(v_px, vx_dt)?;
            let exp_py = arena.add(v_py, vy_dt)?;
            let exp_pz = arena.add(v_pz, vz_dt)?;
            let vx2 = arena.mul(exp_vx, exp_vx)?;
            let vy2 = arena.mul(exp_vy, exp_vy)?;
            let vz2 = arena.mul(exp_vz, exp_vz)?;
            let vxy2 = arena.add(vx2, vy2)?;
            let v2 = arena.add(vxy2, vz2)?;
            let half = arena.f32_lit(0.5);
            let hm = arena.mul(half, v_m)?;
            let exp_e = arena.mul(hm, v2)?;
            if body.vx_rhs != exp_vx
                || body.vy_rhs != exp_vy
                || body.vz_rhs != exp_vz
                || body.px_rhs != exp_px
                || body.py_rhs != exp_py
                || body.pz_rhs != exp_pz
                || body.e_rhs != exp_e
            {
                return Err(
                    "LowerEcsStepExact REJECTED: body does NOT match semi-implicit Euler!".into(),
                );
            }
            Ok(())
        }
    }
}

pub fn verify_proof_arena(
    arena: &mut ColdExprArena,
    proof: &ProofArena,
    root: ProofId,
    contract: FpContract,
    env: Option<&TrustedVarEnvV6>,
) -> Result<(ExprId, ExprId), String> {
    arena.validate_all_and_derive_bounds(env)?;

    let n = proof.steps.len();
    if (root.0 as usize) >= n {
        return Err("Proof root out of bounds".into());
    }
    let mut proved: Vec<(ExprId, ExprId)> = Vec::with_capacity(n);
    for (idx, &step) in proof.steps.iter().enumerate() {
        let check_child = |cid: ProofId| -> Result<(ExprId, ExprId), String> {
            if (cid.0 as usize) >= idx {
                return Err(format!(
                    "Proof DAG cycle / forward-reference REJECTED: step {idx} references {cid:?}"
                ));
            }
            Ok(proved[cid.0 as usize])
        };
        let pair = match step {
            ProofNode::Refl(e) => {
                let _ = arena.get(e)?;
                (e, e)
            }
            ProofNode::Axiom { rule, lhs, rhs } => {
                verify_axiom_arena(arena, rule, lhs, rhs, contract)?;
                (lhs, rhs)
            }
            ProofNode::Sym(inner) => {
                let (l, r) = check_child(inner)?;
                (r, l)
            }
            ProofNode::Trans(p1, p2) => {
                let (l1, m1) = check_child(p1)?;
                let (m2, r2) = check_child(p2)?;
                if m1 != m2 {
                    return Err(format!(
                        "Transitivity mismatch at step {idx}: {m1:?} != {m2:?}"
                    ));
                }
                (l1, r2)
            }
            ProofNode::CongUnary(CongOp::MaxZero, p) => {
                let (l, r) = check_child(p)?;
                (arena.max0(l)?, arena.max0(r)?)
            }
            ProofNode::CongBin(op, p1, p2) => {
                let (l1, r1) = check_child(p1)?;
                let (l2, r2) = check_child(p2)?;
                let mk = |ar: &mut ColdExprArena, a: ExprId, b: ExprId| -> Result<ExprId, String> {
                    match op {
                        CongOp::Add => ar.add(a, b),
                        CongOp::Sub => ar.sub(a, b),
                        CongOp::Mul => ar.mul(a, b),
                        CongOp::Div => ar.div(a, b),
                        CongOp::Rem => ar.rem(a, b),
                        CongOp::MatMul => ar.matmul(a, b),
                        CongOp::BiasAdd => ar.bias_add(a, b),
                        _ => Err(format!("Invalid CongBin op {op:?}")),
                    }
                };
                (mk(arena, l1, l2)?, mk(arena, r1, r2)?)
            }
            ProofNode::CongTernaryFma(pa, pb, pc) => {
                let (la, ra) = check_child(pa)?;
                let (lb, rb) = check_child(pb)?;
                let (lc, rc) = check_child(pc)?;
                (arena.fma(la, lb, lc)?, arena.fma(ra, rb, rc)?)
            }
            ProofNode::CongFusedMbr { pa, pb, pbias, tile, shape_hint, target } => {
                let (la, ra) = check_child(pa)?;
                let (lb, rb) = check_child(pb)?;
                let (lc, rc) = check_child(pbias)?;
                (
                    arena.fused_mbr(la, lb, lc, tile, shape_hint, target)?,
                    arena.fused_mbr(ra, rb, rc, tile, shape_hint, target)?,
                )
            }
            _ => return Err(format!("Malformed proof node at {idx}")),
        };
        proved.push(pair);
    }
    Ok(proved[root.0 as usize])
}

// ----------------------------------------------------------------------------
// 5. Hardened Polyhedral Verifier + Domain-Separated SHA-256 Receipt
// ----------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub struct PolyhedralScheduleWitness {
    pub dim: usize,
    pub unimodular: Vec<Vec<i128>>,
    pub tile_sizes: Vec<Option<i128>>,
    pub parallel_dims: Vec<bool>,
    pub parallel_point_dims: Vec<bool>,
    pub dependences: Vec<Vec<i128>>,
}

fn exact_det(m: &[Vec<i128>]) -> Result<i128, String> {
    let n = m.len();
    for row in m {
        if row.len() != n {
            return Err("Non-square schedule matrix".into());
        }
    }
    match n {
        0 => Err("Empty schedule matrix".into()),
        1 => Ok(m[0][0]),
        2 => {
            let a = m[0][0].checked_mul(m[1][1]).ok_or("det2 overflow")?;
            let b = m[0][1].checked_mul(m[1][0]).ok_or("det2 overflow")?;
            a.checked_sub(b).ok_or_else(|| "det2 sub overflow".into())
        }
        3 => {
            let mut sum = 0i128;
            for c in 0..3 {
                let (c1, c2) = ((c + 1) % 3, (c + 2) % 3);
                let minor = m[1][c1]
                    .checked_mul(m[2][c2])
                    .ok_or("det3 mul")?
                    .checked_sub(m[1][c2].checked_mul(m[2][c1]).ok_or("det3 mul")?)
                    .ok_or("det3 sub")?;
                let term = m[0][c].checked_mul(minor).ok_or("det3 term")?;
                sum = sum.checked_add(term).ok_or("det3 add")?;
            }
            Ok(sum)
        }
        4 => {
            let mut sum = 0i128;
            for c in 0..4 {
                let mut sub = Vec::with_capacity(3);
                for row_src in &m[1..4] {
                    let mut row = Vec::with_capacity(3);
                    for (j, &val) in row_src.iter().enumerate() {
                        if j != c {
                            row.push(val);
                        }
                    }
                    sub.push(row);
                }
                let det3 = exact_det(&sub)?;
                let signed_m = if c % 2 == 0 {
                    m[0][c]
                } else {
                    m[0][c].checked_neg().ok_or("det4 neg")?
                };
                let term = signed_m.checked_mul(det3).ok_or("det4 term")?;
                sum = sum.checked_add(term).ok_or("det4 add")?;
            }
            Ok(sum)
        }
        _ => Err(format!("Unsupported polyhedral dim {n} (max 4)")),
    }
}

pub fn verify_polyhedral_schedule(w: &PolyhedralScheduleWitness) -> Result<[u8; 32], String> {
    if w.dim == 0
        || w.dim > 4
        || w.unimodular.len() != w.dim
        || w.tile_sizes.len() != w.dim
        || w.parallel_dims.len() != w.dim
        || w.parallel_point_dims.len() != w.dim
    {
        return Err("Polyhedral witness dimension mismatch".into());
    }
    let det = exact_det(&w.unimodular)?;
    if det != 1 && det != -1 {
        return Err(format!(
            "Polyhedral bijection REJECTED: det(U) = {det} != +-1"
        ));
    }
    let mut band: Option<(usize, usize)> = None;
    let mut ended_band = false;
    for k in 0..w.dim {
        match w.tile_sizes[k] {
            Some(t) => {
                if t <= 0 {
                    return Err(format!(
                        "Polyhedral tiling REJECTED: dim {k} tile {t} <= 0"
                    ));
                }
                if ended_band {
                    return Err(format!(
                        "Polyhedral non-contiguous tiled band REJECTED: {:?}",
                        w.tile_sizes
                    ));
                }
                band = match band {
                    None => Some((k, k)),
                    Some((s, _)) => Some((s, k)),
                };
            }
            None => {
                if w.parallel_point_dims[k] {
                    return Err(format!("parallel_point_dims[{k}] true on untiled dim"));
                }
                if band.is_some() {
                    ended_band = true;
                }
            }
        }
    }
    for (di, d) in w.dependences.iter().enumerate() {
        if d.len() != w.dim {
            return Err(format!("Dependence vector {di} length mismatch"));
        }
        if let Some(src_lvl) = d.iter().position(|&v| v != 0) {
            if d[src_lvl] < 0 {
                return Err(format!(
                    "Malformed negative source dependence {d:?} at index {di}"
                ));
            }
        }
        let mut dp = vec![0i128; w.dim];
        for r in 0..w.dim {
            let mut acc = 0i128;
            for c in 0..w.dim {
                let p = w.unimodular[r][c]
                    .checked_mul(d[c])
                    .ok_or("U*d mul overflow")?;
                acc = acc.checked_add(p).ok_or("U*d add overflow")?;
            }
            dp[r] = acc;
        }
        let Some(lvl) = dp.iter().position(|&v| v != 0) else {
            continue;
        };
        if dp[lvl] < 0 {
            return Err(format!(
                "Polyhedral legality REJECTED: {d:?} -> {dp:?} negative at dim {lvl}"
            ));
        }
        if let Some((b_start, b_end)) = band {
            if lvl < b_start {
                if w.parallel_dims[lvl] {
                    return Err(format!(
                        "Polyhedral parallelization REJECTED: {dp:?} par outer {lvl}"
                    ));
                }
            } else if lvl <= b_end {
                for (k, &v) in dp.iter().enumerate().take(b_end + 1).skip(b_start) {
                    if v < 0 {
                        return Err(format!(
                            "Polyhedral tiling legality REJECTED: negative dp[{k}]={v}"
                        ));
                    }
                }
                let mut strictly_carried_by_seq_tile = false;
                for (k, &v) in dp.iter().enumerate().take(b_end + 1).skip(b_start) {
                    let tk = w.tile_sizes[k].unwrap();
                    if v > 0 && !strictly_carried_by_seq_tile {
                        if w.parallel_dims[k] {
                            return Err(format!(
                                "Polyhedral tiled inter-tile RACE REJECTED: dp={dp:?} par dim {k}"
                            ));
                        }
                        if v >= tk {
                            strictly_carried_by_seq_tile = true;
                        }
                    }
                }
                let can_stay_in_same_tile =
                    (b_start..=b_end).all(|j| dp[j] < w.tile_sizes[j].unwrap());
                if can_stay_in_same_tile && w.parallel_point_dims[lvl] {
                    return Err(format!(
                        "Polyhedral intra-tile point-loop RACE REJECTED: dp={dp:?} par point dim {lvl}"
                    ));
                }
            } else if w.parallel_dims[lvl] {
                return Err(format!(
                    "Polyhedral parallelization REJECTED: {dp:?} par inner {lvl}"
                ));
            }
        } else if w.parallel_dims[lvl] {
            return Err(format!(
                "Polyhedral parallelization REJECTED: {dp:?} par dim {lvl}"
            ));
        }
    }
    let mut h = Sha256::new_domain(b"PHASE-POLY-V6");
    h.update_u32(6);
    h.update_u64(w.dim as u64);
    for row in &w.unimodular {
        for &v in row {
            h.update_i128(v);
        }
    }
    for &t in &w.tile_sizes {
        match t {
            None => h.update_u8(0),
            Some(v) => {
                h.update_u8(1);
                h.update_i128(v);
            }
        }
    }
    for &p in &w.parallel_dims {
        h.update_u8(p as u8);
    }
    for &p in &w.parallel_point_dims {
        h.update_u8(p as u8);
    }
    h.update_u64(w.dependences.len() as u64);
    for d in &w.dependences {
        for &v in d {
            h.update_i128(v);
        }
    }
    Ok(h.finalize())
}

// ----------------------------------------------------------------------------
// 6. GENERAL BitVec IR Interpreter + Structural `rhs == AShr(acc_lane, sh)`
// ----------------------------------------------------------------------------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BvId(pub u32);

#[derive(Clone, Debug)]
pub enum BvOp {
    Input(usize),
    Const(i128),
    Add(BvId, BvId),
    Sub(BvId, BvId),
    Mul(BvId, BvId),
    SDiv(BvId, BvId),
    UDiv(BvId, BvId),
    Shl(BvId, BvId),
    LShr(BvId, BvId),
    AShr(BvId, BvId),
    BitAnd(BvId, BvId),
    BitOr(BvId, BvId),
    BitXor(BvId, BvId),
    BitExtract(BvId, u8),
    XnorBit(BvId, BvId),
    Wrap { val: BvId, signed: bool, bits: u16 },
    Select { cond: BvId, t: BvId, f: BvId },
    Eq(BvId, BvId),
}

#[derive(Default)]
pub struct BvArena {
    pub nodes: Vec<BvOp>,
}

impl BvArena {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn push(&mut self, op: BvOp) -> BvId {
        let id = BvId(self.nodes.len() as u32);
        self.nodes.push(op);
        id
    }

    fn validate_dag(&self, num_inputs: usize) -> Result<(), String> {
        for (idx, op) in self.nodes.iter().enumerate() {
            let chk = |c: BvId| -> Result<(), String> {
                if (c.0 as usize) >= idx {
                    Err(format!(
                        "BitVec IR cycle/forward ref at node {idx} -> {c:?}"
                    ))
                } else {
                    Ok(())
                }
            };
            match *op {
                BvOp::Input(i) => {
                    if i >= num_inputs {
                        return Err(format!("BitVec Input({i}) >= num_inputs {num_inputs}"));
                    }
                }
                BvOp::Const(_) => {}
                BvOp::BitExtract(a, bit) => {
                    chk(a)?;
                    if bit >= 128 {
                        return Err(format!("BitExtract bit {bit} >= 128"));
                    }
                }
                BvOp::Wrap { val, bits, .. } => {
                    chk(val)?;
                    if !matches!(bits, 1 | 4 | 8 | 16 | 32 | 64) {
                        return Err(format!("Unsupported Wrap width {bits}"));
                    }
                }
                BvOp::Add(a, b)
                | BvOp::Sub(a, b)
                | BvOp::Mul(a, b)
                | BvOp::SDiv(a, b)
                | BvOp::UDiv(a, b)
                | BvOp::Shl(a, b)
                | BvOp::LShr(a, b)
                | BvOp::AShr(a, b)
                | BvOp::BitAnd(a, b)
                | BvOp::BitOr(a, b)
                | BvOp::BitXor(a, b)
                | BvOp::XnorBit(a, b)
                | BvOp::Eq(a, b) => {
                    chk(a)?;
                    chk(b)?;
                }
                BvOp::Select { cond, t, f } => {
                    chk(cond)?;
                    chk(t)?;
                    chk(f)?;
                }
            }
        }
        Ok(())
    }

    fn eval_all(&self, inputs: &[i128], vals: &mut Vec<i128>) -> Result<(), String> {
        vals.clear();
        for op in &self.nodes {
            let v: i128 = match *op {
                BvOp::Input(i) => inputs[i],
                BvOp::Const(c) => c,
                BvOp::Add(a, b) => vals[a.0 as usize]
                    .checked_add(vals[b.0 as usize])
                    .ok_or("BvOp::Add overflow")?,
                BvOp::Sub(a, b) => vals[a.0 as usize]
                    .checked_sub(vals[b.0 as usize])
                    .ok_or("BvOp::Sub overflow")?,
                BvOp::Mul(a, b) => vals[a.0 as usize]
                    .checked_mul(vals[b.0 as usize])
                    .ok_or("BvOp::Mul overflow")?,
                BvOp::SDiv(a, b) => {
                    let (av, bv) = (vals[a.0 as usize], vals[b.0 as usize]);
                    if bv == 0 {
                        return Err("BvOp::SDiv by zero".into());
                    }
                    av.checked_div(bv).ok_or("BvOp::SDiv overflow")?
                }
                BvOp::UDiv(a, b) => {
                    let (av, bv) = (vals[a.0 as usize], vals[b.0 as usize]);
                    if av < 0 || bv <= 0 {
                        return Err("BvOp::UDiv invalid operand".into());
                    }
                    av / bv
                }
                BvOp::Shl(a, b) => {
                    let (av, sh) = (vals[a.0 as usize], vals[b.0 as usize]);
                    if !(0..128).contains(&sh) {
                        return Err(format!("BvOp::Shl OOB shift {sh}"));
                    }
                    let sh_u = sh as u32;
                    let res = av.wrapping_shl(sh_u);
                    if (res >> sh_u) != av {
                        return Err(format!(
                            "BvOp::Shl signed i128 overflow (E6a): {av} << {sh}"
                        ));
                    }
                    res
                }
                BvOp::LShr(a, b) => {
                    let (av, sh) = (vals[a.0 as usize], vals[b.0 as usize]);
                    if av < 0 || !(0..128).contains(&sh) {
                        return Err(format!("BvOp::LShr invalid operand av={av}, sh={sh}"));
                    }
                    ((av as u128) >> (sh as u32)) as i128
                }
                BvOp::AShr(a, b) => {
                    let sh = vals[b.0 as usize];
                    if !(0..128).contains(&sh) {
                        return Err(format!("BvOp::AShr OOB shift {sh}"));
                    }
                    vals[a.0 as usize] >> (sh as u32)
                }
                BvOp::BitAnd(a, b) => vals[a.0 as usize] & vals[b.0 as usize],
                BvOp::BitOr(a, b) => vals[a.0 as usize] | vals[b.0 as usize],
                BvOp::BitXor(a, b) => vals[a.0 as usize] ^ vals[b.0 as usize],
                BvOp::BitExtract(a, bit) => (((vals[a.0 as usize] as u128) >> bit) & 1) as i128,
                BvOp::XnorBit(a, b) => ((!(vals[a.0 as usize] ^ vals[b.0 as usize])) & 1) as i128,
                BvOp::Wrap { val, signed, bits } => {
                    let mask: u128 = (1u128 << bits) - 1;
                    let low = (vals[val.0 as usize] as u128) & mask;
                    if signed {
                        let sign_bit = 1u128 << (bits - 1);
                        if (low & sign_bit) != 0 {
                            (low as i128) - (1i128 << bits)
                        } else {
                            low as i128
                        }
                    } else {
                        low as i128
                    }
                }
                BvOp::Select { cond, t, f } => {
                    if vals[cond.0 as usize] != 0 {
                        vals[t.0 as usize]
                    } else {
                        vals[f.0 as usize]
                    }
                }
                BvOp::Eq(a, b) => {
                    if vals[a.0 as usize] == vals[b.0 as usize] {
                        1
                    } else {
                        0
                    }
                }
            };
            vals.push(v);
        }
        Ok(())
    }

    fn hash_into(&self, h: &mut Sha256) {
        h.update_u64(self.nodes.len() as u64);
        for op in &self.nodes {
            match *op {
                BvOp::Input(i) => {
                    h.update_u8(1);
                    h.update_u64(i as u64);
                }
                BvOp::Const(c) => {
                    h.update_u8(2);
                    h.update_i128(c);
                }
                BvOp::Add(a, b) => {
                    h.update_u8(3);
                    h.update_u32(a.0);
                    h.update_u32(b.0);
                }
                BvOp::Sub(a, b) => {
                    h.update_u8(4);
                    h.update_u32(a.0);
                    h.update_u32(b.0);
                }
                BvOp::Mul(a, b) => {
                    h.update_u8(5);
                    h.update_u32(a.0);
                    h.update_u32(b.0);
                }
                BvOp::SDiv(a, b) => {
                    h.update_u8(6);
                    h.update_u32(a.0);
                    h.update_u32(b.0);
                }
                BvOp::UDiv(a, b) => {
                    h.update_u8(7);
                    h.update_u32(a.0);
                    h.update_u32(b.0);
                }
                BvOp::Shl(a, b) => {
                    h.update_u8(8);
                    h.update_u32(a.0);
                    h.update_u32(b.0);
                }
                BvOp::LShr(a, b) => {
                    h.update_u8(9);
                    h.update_u32(a.0);
                    h.update_u32(b.0);
                }
                BvOp::AShr(a, b) => {
                    h.update_u8(10);
                    h.update_u32(a.0);
                    h.update_u32(b.0);
                }
                BvOp::BitAnd(a, b) => {
                    h.update_u8(11);
                    h.update_u32(a.0);
                    h.update_u32(b.0);
                }
                BvOp::BitOr(a, b) => {
                    h.update_u8(12);
                    h.update_u32(a.0);
                    h.update_u32(b.0);
                }
                BvOp::BitXor(a, b) => {
                    h.update_u8(13);
                    h.update_u32(a.0);
                    h.update_u32(b.0);
                }
                BvOp::BitExtract(a, b) => {
                    h.update_u8(14);
                    h.update_u32(a.0);
                    h.update_u8(b);
                }
                BvOp::XnorBit(a, b) => {
                    h.update_u8(15);
                    h.update_u32(a.0);
                    h.update_u32(b.0);
                }
                BvOp::Wrap { val, signed, bits } => {
                    h.update_u8(16);
                    h.update_u32(val.0);
                    h.update_u8(signed as u8);
                    h.update_u16(bits);
                }
                BvOp::Select { cond, t, f } => {
                    h.update_u8(17);
                    h.update_u32(cond.0);
                    h.update_u32(t.0);
                    h.update_u32(f.0);
                }
                BvOp::Eq(a, b) => {
                    h.update_u8(18);
                    h.update_u32(a.0);
                    h.update_u32(b.0);
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct AccumulatorSafetySpec {
    pub acc_signed: bool,
    pub acc_bits: u16,
    pub k_lanes: u64,
    pub acc_lane_node: BvId,
    pub post_accum_ashr: u8,
}

#[derive(Clone, Debug)]
pub struct BitVecProofReport {
    pub cases_checked: usize,
    pub lane_min: i128,
    pub lane_max: i128,
    pub acc_lane_min: i128,
    pub acc_lane_max: i128,
    pub derived_scale: i128,
    pub k_max_safe: Option<u64>,
    pub receipt: [u8; 32],
}

pub fn verify_bitvec_ir_exhaustive(
    arena: &BvArena,
    lhs: BvId,
    rhs: BvId,
    input_domains: &[Vec<i128>],
    acc_safety: Option<&AccumulatorSafetySpec>,
) -> Result<BitVecProofReport, String> {
    arena.validate_dag(input_domains.len())?;
    let n_nodes = arena.nodes.len();
    if (lhs.0 as usize) >= n_nodes || (rhs.0 as usize) >= n_nodes {
        return Err("BitVec root out of bounds".into());
    }
    if let Some(spec) = acc_safety {
        if (spec.acc_lane_node.0 as usize) >= n_nodes {
            return Err("BitVec acc_lane_node out of bounds".into());
        }
        if spec.post_accum_ashr >= 62 {
            return Err(format!(
                "BitVec post_accum_ashr {} >= 62 unsupported",
                spec.post_accum_ashr
            ));
        }
        if spec.k_lanes == 0 {
            return Err("BitVec k_lanes == 0 invalid".into());
        }
        if spec.post_accum_ashr == 0 {
            if rhs != spec.acc_lane_node {
                return Err(format!(
                    "BitVec structural link REJECTED (PW4-6): post_accum_ashr=0 requires rhs({rhs:?}) == acc_lane_node({:?})",
                    spec.acc_lane_node
                ));
            }
        } else {
            match arena.nodes[rhs.0 as usize] {
                BvOp::AShr(acc_child, sh_child) if acc_child == spec.acc_lane_node => {
                    match arena.nodes[sh_child.0 as usize] {
                        BvOp::Const(c) if c == spec.post_accum_ashr as i128 => {}
                        ref other => {
                            return Err(format!(
                                "BitVec structural link REJECTED (PW4-6): rhs AShr shift {other:?} != Const({})",
                                spec.post_accum_ashr
                            ));
                        }
                    }
                }
                ref other => {
                    return Err(format!(
                        "BitVec structural link REJECTED (PW4-6): rhs={rhs:?} ({other:?}) is NOT AShr(acc_lane_node={:?}, Const({}))",
                        spec.acc_lane_node, spec.post_accum_ashr
                    ));
                }
            }
        }
    }
    if input_domains.is_empty() {
        return Err("BitVec input domains cannot be empty".into());
    }
    let mut total_cases: usize = 1;
    for d in input_domains {
        if d.is_empty() {
            return Err("Empty input domain".into());
        }
        total_cases = total_cases
            .checked_mul(d.len())
            .ok_or("Domain product overflow")?;
        if total_cases > 65_536 {
            return Err(format!(
                "Domain size {total_cases} exceeds safe verifier cap (65536)"
            ));
        }
    }

    let nd = input_domains.len();
    let mut idxs = vec![0usize; nd];
    let mut inputs = vec![0i128; nd];
    let mut vals = Vec::with_capacity(n_nodes);
    let mut lane_min = i128::MAX;
    let mut lane_max = i128::MIN;
    let mut acc_min_obs = i128::MAX;
    let mut acc_max_obs = i128::MIN;
    let mut checked = 0usize;

    let derived_scale: i128 = match acc_safety {
        Some(spec) => 1i128 << (spec.post_accum_ashr as u32),
        None => 1i128,
    };

    loop {
        for i in 0..nd {
            inputs[i] = input_domains[i][idxs[i]];
        }
        arena.eval_all(&inputs, &mut vals)?;
        let lv = vals[lhs.0 as usize];
        let rv = vals[rhs.0 as usize];
        let _ = black_box(lv ^ rv);
        if lv != rv {
            return Err(format!(
                "BitVec IR mismatch at inputs={inputs:?}: lhs={lv} != rhs={rv}"
            ));
        }
        if lv < lane_min {
            lane_min = lv;
        }
        if lv > lane_max {
            lane_max = lv;
        }

        if let Some(spec) = acc_safety {
            let av = vals[spec.acc_lane_node.0 as usize];
            let expected_av = lv
                .checked_mul(derived_scale)
                .ok_or("acc_lane_node scale overflow")?;
            if av != expected_av {
                return Err(format!(
                    "BitVec IR acc_lane_node mismatch (E6a) at inputs={inputs:?}: acc_lane={av} != lhs({lv}) * 2^{} ({expected_av})",
                    spec.post_accum_ashr
                ));
            }
            if av < acc_min_obs {
                acc_min_obs = av;
            }
            if av > acc_max_obs {
                acc_max_obs = av;
            }
        } else {
            acc_min_obs = lane_min;
            acc_max_obs = lane_max;
        }
        checked += 1;

        let mut carry = true;
        for i in (0..nd).rev() {
            if carry {
                idxs[i] += 1;
                if idxs[i] < input_domains[i].len() {
                    carry = false;
                } else {
                    idxs[i] = 0;
                }
            }
        }
        if carry {
            break;
        }
    }

    let mut k_max_safe_out = None;
    if let Some(spec) = acc_safety {
        let (acc_min, acc_max) = ValueType::int_range(spec.acc_signed, spec.acc_bits)?;
        if !spec.acc_signed && acc_min_obs < 0 {
            return Err(format!(
                "Negative accumulated lane value {acc_min_obs} in unsigned u{}",
                spec.acc_bits
            ));
        }
        let max_k_pos: i128 = if acc_max_obs > 0 {
            acc_max / acc_max_obs
        } else {
            i128::MAX
        };
        let max_k_neg: i128 = if acc_min_obs < 0 {
            acc_min / acc_min_obs
        } else {
            i128::MAX
        };
        let k_max_safe = max_k_pos.min(max_k_neg).min(u64::MAX as i128) as u64;
        k_max_safe_out = Some(k_max_safe);
        if spec.k_lanes > k_max_safe {
            return Err(format!(
                "Accumulator OVERFLOW REJECTED: K={} > K_max_safe={k_max_safe} for {}-bit {} acc (IR-derived lane [{acc_min_obs}..{acc_max_obs}])",
                spec.k_lanes,
                spec.acc_bits,
                if spec.acc_signed { "signed" } else { "unsigned" }
            ));
        }
    }

    let mut h = Sha256::new_domain(b"PHASE-BV-V6");
    h.update_u32(6);
    arena.hash_into(&mut h);
    h.update_u32(lhs.0);
    h.update_u32(rhs.0);
    h.update_u64(input_domains.len() as u64);
    for d in input_domains {
        h.update_u64(d.len() as u64);
        for &v in d {
            h.update_i128(v);
        }
    }
    match acc_safety {
        None => h.update_u8(0),
        Some(spec) => {
            h.update_u8(1);
            h.update_u8(spec.acc_signed as u8);
            h.update_u16(spec.acc_bits);
            h.update_u64(spec.k_lanes);
            h.update_u32(spec.acc_lane_node.0);
            h.update_u8(spec.post_accum_ashr);
            h.update_u64(k_max_safe_out.unwrap_or(0));
        }
    }
    Ok(BitVecProofReport {
        cases_checked: checked,
        lane_min,
        lane_max,
        acc_lane_min: acc_min_obs,
        acc_lane_max: acc_max_obs,
        derived_scale,
        k_max_safe: k_max_safe_out,
        receipt: h.finalize(),
    })
}

// ----------------------------------------------------------------------------
// 7. TRUSTED HIR-TO-WITNESS FRONTEND & PW5-RECEIPT COMMITMENT
// ----------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub enum HirExpr {
    Var { id: NodeId, name: String, ty: ValueType },
    Opaque { id: NodeId, label: String },
    IntLit { id: NodeId, value: i128, signed: bool, bits: u16 },
    FloatLit { id: NodeId, bits: u64, width: u16 },
    BinOp {
        id: NodeId,
        op: &'static str,
        lhs: Box<HirExpr>,
        rhs: Box<HirExpr>,
        ty: ValueType,
    },
    BiasAdd { id: NodeId, lhs: Box<HirExpr>, rhs: Box<HirExpr>, ty: ValueType },
    SliceIndex { id: NodeId, slice: String, idx: Box<HirExpr>, elem_ty: ValueType },
    Call { id: NodeId, name: String, args: Vec<HirExpr>, ty: ValueType, effect_mask: u16 },
    MaxZero { id: NodeId, inner: Box<HirExpr>, ty: ValueType },
}

impl HirExpr {
    pub fn node_id(&self) -> NodeId {
        match self {
            HirExpr::Var { id, .. }
            | HirExpr::Opaque { id, .. }
            | HirExpr::IntLit { id, .. }
            | HirExpr::FloatLit { id, .. }
            | HirExpr::BinOp { id, .. }
            | HirExpr::BiasAdd { id, .. }
            | HirExpr::SliceIndex { id, .. }
            | HirExpr::Call { id, .. }
            | HirExpr::MaxZero { id, .. } => *id,
        }
    }
}

pub struct TrustedHirContext {
    pub contract: FpContract,
    pub env: TrustedVarEnvV6,
}

/// Iterative explicit-stack HIR lowerer (zero recursion; survives 60k+ deep HirExpr trees).
fn lower_hir_trusted(
    root_hir: &HirExpr,
    _ctx: &TrustedHirContext,
    arena: &mut ColdExprArena,
    node_map: &mut HashMap<NodeId, ExprId>,
) -> Result<ExprId, String> {
    enum Frame<'a> {
        Enter(&'a HirExpr),
        Finish(&'a HirExpr, usize),
    }

    let mut stack: Vec<Frame<'_>> = Vec::with_capacity(64);
    let mut results: Vec<ExprId> = Vec::with_capacity(64);
    stack.push(Frame::Enter(root_hir));

    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Enter(hir) => match hir {
                HirExpr::Var { name, ty, .. } => {
                    let sym = arena.sym(name);
                    let eid = arena.intern_node(ArenaExpr { op: ExprOp::Var(sym), ty: *ty })?;
                    if node_map.insert(hir.node_id(), eid).is_some() {
                        return Err(format!("Duplicate NodeId {:?} in HIR subtree", hir.node_id()));
                    }
                    results.push(eid);
                }
                HirExpr::Opaque { label, .. } => {
                    let sym = arena.sym(label);
                    let eid = arena.intern_node(ArenaExpr {
                        op: ExprOp::Opaque(sym),
                        ty: ValueType::Opaque,
                    })?;
                    if node_map.insert(hir.node_id(), eid).is_some() {
                        return Err(format!("Duplicate NodeId {:?} in HIR subtree", hir.node_id()));
                    }
                    results.push(eid);
                }
                HirExpr::IntLit { value, signed, bits, .. } => {
                    let eid = arena.intern_node(ArenaExpr {
                        op: ExprOp::const_int(*value, *signed, *bits),
                        ty: ValueType::Int { signed: *signed, bits: *bits },
                    })?;
                    if node_map.insert(hir.node_id(), eid).is_some() {
                        return Err(format!("Duplicate NodeId {:?} in HIR subtree", hir.node_id()));
                    }
                    results.push(eid);
                }
                HirExpr::FloatLit { bits, width, .. } => {
                    let eid = arena.intern_node(ArenaExpr {
                        op: ExprOp::ConstFloat { bits: *bits, width: *width },
                        ty: ValueType::Float(*width),
                    })?;
                    if node_map.insert(hir.node_id(), eid).is_some() {
                        return Err(format!("Duplicate NodeId {:?} in HIR subtree", hir.node_id()));
                    }
                    results.push(eid);
                }
                HirExpr::BinOp { lhs, rhs, .. } | HirExpr::BiasAdd { lhs, rhs, .. } => {
                    let base = results.len();
                    stack.push(Frame::Finish(hir, base));
                    stack.push(Frame::Enter(rhs));
                    stack.push(Frame::Enter(lhs));
                }
                HirExpr::SliceIndex { idx, .. } => {
                    let base = results.len();
                    stack.push(Frame::Finish(hir, base));
                    stack.push(Frame::Enter(idx));
                }
                HirExpr::Call { args, .. } => {
                    let base = results.len();
                    stack.push(Frame::Finish(hir, base));
                    for a in args.iter().rev() {
                        stack.push(Frame::Enter(a));
                    }
                }
                HirExpr::MaxZero { inner, .. } => {
                    let base = results.len();
                    stack.push(Frame::Finish(hir, base));
                    stack.push(Frame::Enter(inner));
                }
            },
            Frame::Finish(hir, base) => {
                let eid = match hir {
                    HirExpr::BinOp { op, ty, .. } => {
                        let l = results[base];
                        let r = results[base + 1];
                        results.truncate(base);
                        let eop = match *op {
                            "+" => ExprOp::Add(l, r),
                            "-" => ExprOp::Sub(l, r),
                            "*" => ExprOp::Mul(l, r),
                            "/" => ExprOp::Div(l, r),
                            "%" => ExprOp::Rem(l, r),
                            "@" => ExprOp::MatMul(l, r),
                            "<<" => ExprOp::Shl(l, r),
                            ">>" => ExprOp::ShrU(l, r),
                            _ => return Err(format!("Unsupported HIR BinOp {op}")),
                        };
                        arena.intern_node(ArenaExpr { op: eop, ty: *ty })?
                    }
                    HirExpr::BiasAdd { ty, .. } => {
                        let l = results[base];
                        let r = results[base + 1];
                        results.truncate(base);
                        arena.intern_node(ArenaExpr { op: ExprOp::BiasAdd(l, r), ty: *ty })?
                    }
                    HirExpr::SliceIndex { slice, elem_ty, .. } => {
                        let i = results[base];
                        results.truncate(base);
                        let sym = arena.sym(slice);
                        arena.intern_node(ArenaExpr {
                            op: ExprOp::SliceRead { buf: sym, idx: i },
                            ty: *elem_ty,
                        })?
                    }
                    HirExpr::Call { name, ty, effect_mask, .. } => {
                        let a_ids = results[base..].to_vec();
                        results.truncate(base);
                        let sym = arena.sym(name);
                        arena.intern_node(ArenaExpr {
                            op: ExprOp::Call(Box::new(CallData {
                                name: sym,
                                effect_mask: *effect_mask,
                                args: a_ids,
                            })),
                            ty: *ty,
                        })?
                    }
                    HirExpr::MaxZero { ty, .. } => {
                        let i = results[base];
                        results.truncate(base);
                        arena.intern_node(ArenaExpr { op: ExprOp::MaxZero(i), ty: *ty })?
                    }
                    _ => unreachable!(),
                };
                if node_map.insert(hir.node_id(), eid).is_some() {
                    return Err(format!("Duplicate NodeId {:?} in HIR subtree", hir.node_id()));
                }
                results.push(eid);
            }
        }
    }

    results
        .pop()
        .ok_or_else(|| "Empty HIR lowering result".to_string())
}

pub fn compute_witness_receipt(
    arena: &ColdExprArena,
    contract: FpContract,
    env: Option<&TrustedVarEnvV6>,
    src: ExprId,
    dst: ExprId,
) -> [u8; 32] {
    let mut h = Sha256::new_domain(b"PHASE-WITNESS-V6");
    h.update_u32(6);
    h.update_u8(contract as u8);
    match env {
        None => h.update_u8(0),
        Some(e) => {
            h.update_u8(1);
            e.hash_into(&mut h);
        }
    }
    let mut visit_id = vec![u32::MAX; arena.nodes.len()];
    let mut sym_seen = vec![u32::MAX; arena.id_to_sym.len()];
    let mut stack = Vec::with_capacity(1024);
    let mut next_vid = 0u32;
    let mut next_sym_vid = 0u32;
    arena.hash_expr_dag(
        b"SRC",
        src,
        &mut h,
        &mut visit_id,
        &mut next_vid,
        &mut sym_seen,
        &mut next_sym_vid,
        &mut stack,
    );
    arena.hash_expr_dag(
        b"DST",
        dst,
        &mut h,
        &mut visit_id,
        &mut next_vid,
        &mut sym_seen,
        &mut next_sym_vid,
        &mut stack,
    );
    h.finalize()
}

pub fn verify_hir_egraph_opt(
    raw_hir: &HirExpr,
    ctx: &TrustedHirContext,
    opt: &EGraphNodeOpt,
) -> Result<[u8; 32], String> {
    let mut arena = ColdExprArena::new();
    let mut node_map = HashMap::new();
    let src = lower_hir_trusted(raw_hir, ctx, &mut arena, &mut node_map)?;
    let src_node = arena.get(src)?.clone();
    let mut prf = ProofArena::new();

    let lookup_nid = |nid: NodeId| -> Result<ExprId, String> {
        node_map
            .get(&nid)
            .copied()
            .ok_or_else(|| format!("NodeId {nid:?} not found in HIR subtree"))
    };

    let (dst, root) = match opt {
        EGraphNodeOpt::ConstInt { value, signed, bits } => {
            let c = arena.intern_node(ArenaExpr {
                op: ExprOp::const_int(*value, *signed, *bits),
                ty: ValueType::Int { signed: *signed, bits: *bits },
            })?;
            let rule = match src_node.op {
                ExprOp::Mul(_, _) => RuleId::MulZeroTotal,
                ExprOp::Sub(_, _) => RuleId::SubSelfTotal,
                _ => return Err("ConstInt fold requires Mul(_,0) or Sub(x,x)".into()),
            };
            (c, prf.push(ProofNode::Axiom { rule, lhs: src, rhs: c }))
        }
        EGraphNodeOpt::ConstFloat { value, bits, width } => {
            validate_const_float_value_bits(*value, *bits, *width)?;
            let c = arena.intern_node(ArenaExpr {
                op: ExprOp::ConstFloat { bits: *bits, width: *width },
                ty: ValueType::Float(*width),
            })?;
            let rule = match src_node.op {
                ExprOp::Mul(_, _) => RuleId::MulZeroTotal,
                ExprOp::Sub(_, _) => RuleId::SubSelfTotal,
                _ => return Err("ConstFloat fold requires Mul(_, +0.0) or Sub(x,x)".into()),
            };
            (c, prf.push(ProofNode::Axiom { rule, lhs: src, rhs: c }))
        }
        EGraphNodeOpt::Identity(target_nid) => {
            let target = lookup_nid(*target_nid)?;
            let rule = match src_node.op {
                ExprOp::Add(_, _) => RuleId::AddZero,
                ExprOp::Sub(_, _) => RuleId::SubZero,
                ExprOp::Mul(_, _) => RuleId::MulOne,
                ExprOp::Shl(_, _) | ExprOp::ShrU(_, _) => RuleId::ShiftZero,
                _ => {
                    return Err(
                        "Identity fold requires Add(_, 0), Sub(_, 0), Mul(_, 1), or Shl/ShrU(_, 0)"
                            .into(),
                    )
                }
            };
            (
                target,
                prf.push(ProofNode::Axiom { rule, lhs: src, rhs: target }),
            )
        }
        EGraphNodeOpt::ShiftLeft { base, shift } => {
            let base_id = lookup_nid(*base)?;
            let (signed, bits) = match src_node.ty {
                ValueType::Int { signed, bits } => (signed, bits),
                _ => return Err("ShiftLeft requires Int".into()),
            };
            let sh = arena.intern_node(ArenaExpr {
                op: ExprOp::const_int(*shift as i128, signed, bits),
                ty: src_node.ty,
            })?;
            let dst = arena.intern_node(ArenaExpr {
                op: ExprOp::Shl(base_id, sh),
                ty: src_node.ty,
            })?;
            (
                dst,
                prf.push(ProofNode::Axiom {
                    rule: RuleId::MulPow2ToShl,
                    lhs: src,
                    rhs: dst,
                }),
            )
        }
        EGraphNodeOpt::ShiftRightU { base, shift } => {
            let base_id = lookup_nid(*base)?;
            let (signed, bits) = match src_node.ty {
                ValueType::Int { signed, bits } => (signed, bits),
                _ => return Err("ShiftRightU requires Int".into()),
            };
            let sh = arena.intern_node(ArenaExpr {
                op: ExprOp::const_int(*shift as i128, signed, bits),
                ty: src_node.ty,
            })?;
            let dst = arena.intern_node(ArenaExpr {
                op: ExprOp::ShrU(base_id, sh),
                ty: src_node.ty,
            })?;
            (
                dst,
                prf.push(ProofNode::Axiom {
                    rule: RuleId::UDivPow2ToShr,
                    lhs: src,
                    rhs: dst,
                }),
            )
        }
        EGraphNodeOpt::Fma { a, b, c, fast_math, in_par_reduce } => {
            if *fast_math && ctx.contract < FpContract::FastMath {
                return Err("Forged fast_math=true REJECTED".into());
            }
            if *in_par_reduce && ctx.contract < FpContract::ParReduce {
                return Err("Forged in_par_reduce=true REJECTED".into());
            }
            let (ea, eb, ec) = (lookup_nid(*a)?, lookup_nid(*b)?, lookup_nid(*c)?);
            let f = arena.fma(ea, eb, ec)?;
            (
                f,
                prf.push(ProofNode::Axiom {
                    rule: RuleId::FmaContract,
                    lhs: src,
                    rhs: f,
                }),
            )
        }
        EGraphNodeOpt::FusedMatMulBiasRelu { a, b, bias, tile, shape_hint, target } => {
            let (ea, eb, ebias) = (lookup_nid(*a)?, lookup_nid(*b)?, lookup_nid(*bias)?);
            let f = arena.fused_mbr(ea, eb, ebias, *tile, *shape_hint, *target)?;
            (
                f,
                prf.push(ProofNode::Axiom {
                    rule: RuleId::FuseMatMulBiasRelu,
                    lhs: src,
                    rhs: f,
                }),
            )
        }
        EGraphNodeOpt::SwapCommutativeAdd => {
            let ExprOp::Add(a, b) = src_node.op else {
                return Err("root not Add".into());
            };
            let swapped = arena.add(b, a)?;
            (
                swapped,
                prf.push(ProofNode::Axiom {
                    rule: RuleId::AddComm,
                    lhs: src,
                    rhs: swapped,
                }),
            )
        }
        EGraphNodeOpt::SwapCommutativeMul => {
            let ExprOp::Mul(a, b) = src_node.op else {
                return Err("root not Mul".into());
            };
            let swapped = arena.mul(b, a)?;
            (
                swapped,
                prf.push(ProofNode::Axiom {
                    rule: RuleId::MulComm,
                    lhs: src,
                    rhs: swapped,
                }),
            )
        }
        EGraphNodeOpt::ReassocAddRight => {
            let ExprOp::Add(ab, c) = src_node.op else {
                return Err("root not Add".into());
            };
            let ExprOp::Add(a, b) = arena.get(ab)?.op else {
                return Err("LHS not Add".into());
            };
            let bc = arena.add(b, c)?;
            let dst = arena.add(a, bc)?;
            (
                dst,
                prf.push(ProofNode::Axiom {
                    rule: RuleId::AddAssoc,
                    lhs: src,
                    rhs: dst,
                }),
            )
        }
        EGraphNodeOpt::ReassocMulRight => {
            let ExprOp::Mul(ab, c) = src_node.op else {
                return Err("root not Mul".into());
            };
            let ExprOp::Mul(a, b) = arena.get(ab)?.op else {
                return Err("LHS not Mul".into());
            };
            let bc = arena.mul(b, c)?;
            let dst = arena.mul(a, bc)?;
            (
                dst,
                prf.push(ProofNode::Axiom {
                    rule: RuleId::MulAssoc,
                    lhs: src,
                    rhs: dst,
                }),
            )
        }
        EGraphNodeOpt::ShiftRightS { .. }
        | EGraphNodeOpt::BitAndMask { .. }
        | EGraphNodeOpt::Rotl { .. }
        | EGraphNodeOpt::Rotr { .. }
        | EGraphNodeOpt::MulConstFloat { .. }
        | EGraphNodeOpt::UnaryNeg { .. }
        | EGraphNodeOpt::UnaryNot { .. }
        | EGraphNodeOpt::BitXor { .. }
        | EGraphNodeOpt::BitAdd { .. }
        | EGraphNodeOpt::BitSub { .. }
        | EGraphNodeOpt::FactoredMul { .. }
        | EGraphNodeOpt::Fms { .. }
        | EGraphNodeOpt::Fnma { .. }
        | EGraphNodeOpt::FmaConst { .. } => {
            return Err("extended v2.8 superopt variant not lowered into witness_v6 kernel".into());
        }
    };

    let (proved_l, proved_r) =
        verify_proof_arena(&mut arena, &prf, root, ctx.contract, Some(&ctx.env))?;
    if proved_l != src || proved_r != dst {
        return Err("Trusted Kernel endpoint mismatch!".into());
    }
    Ok(compute_witness_receipt(
        &arena,
        ctx.contract,
        Some(&ctx.env),
        src,
        dst,
    ))
}
