//! Pure-Rust arbitrary-precision Ross-Selinger `Z[omega]` GridSynth + exact KMM synthesis.
//!
//! Zero external dependencies: uses exact arbitrary-precision `BigInt`, `BigZRt2`, `BigZOmega`,
//! Q192 fixed-point trigonometry, 4D-LLL lattice reduction, Schnorr-Euchner sphere enumeration,
//! and exact algebraic `BigZOmega` KMM verification (`kmm_exact_synth_big` + `verify_kmm_exact_big`).

use std::cmp::Ordering;
use std::collections::HashMap;
use std::f64::consts::PI;

use crate::{AngleValue, GateOp, QasmError, QuantumCircuit};

// ----------------------------------------------------------------------------
// 1. Exact Arbitrary-Precision Signed BigInt (Base 2^32)
// ----------------------------------------------------------------------------
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BigInt {
    neg: bool,
    limbs: Vec<u32>,
}

impl BigInt {
    pub(crate) fn zero() -> Self {
        Self {
            neg: false,
            limbs: Vec::new(),
        }
    }
    pub(crate) fn one() -> Self {
        Self {
            neg: false,
            limbs: vec![1],
        }
    }
    pub(crate) fn from_u64(v: u64) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let lo = v as u32;
        let hi = (v >> 32) as u32;
        if hi == 0 {
            Self {
                neg: false,
                limbs: vec![lo],
            }
        } else {
            Self {
                neg: false,
                limbs: vec![lo, hi],
            }
        }
    }
    pub(crate) fn from_i64(v: i64) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let neg = v < 0;
        let mut r = Self::from_u64(v.unsigned_abs());
        r.neg = neg;
        r
    }
    fn norm(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
        if self.limbs.is_empty() {
            self.neg = false;
        }
    }
    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }
    fn is_one(&self) -> bool {
        !self.neg && self.limbs.len() == 1 && self.limbs[0] == 1
    }
    fn is_neg(&self) -> bool {
        self.neg && !self.limbs.is_empty()
    }
    fn is_even(&self) -> bool {
        self.limbs.is_empty() || (self.limbs[0] & 1) == 0
    }
    pub(crate) fn neg(&self) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        Self {
            neg: !self.neg,
            limbs: self.limbs.clone(),
        }
    }
    fn abs(&self) -> Self {
        Self {
            neg: false,
            limbs: self.limbs.clone(),
        }
    }
    fn bit_len(&self) -> usize {
        if self.limbs.is_empty() {
            return 0;
        }
        let top = *self.limbs.last().unwrap();
        (self.limbs.len() - 1) * 32 + (32 - top.leading_zeros() as usize)
    }
    fn get_bit(&self, b: usize) -> bool {
        let li = b >> 5;
        if li >= self.limbs.len() {
            return false;
        }
        ((self.limbs[li] >> (b & 31)) & 1) != 0
    }
    fn low_u32(&self) -> u32 {
        self.limbs.first().copied().unwrap_or(0)
    }
    fn to_f64(&self) -> f64 {
        let mut acc = 0.0f64;
        for &l in self.limbs.iter().rev() {
            acc = acc * 4294967296.0 + (l as f64);
        }
        if self.neg { -acc } else { acc }
    }
    fn cmp_mag(a: &[u32], b: &[u32]) -> Ordering {
        match a.len().cmp(&b.len()) {
            Ordering::Equal => {
                for i in (0..a.len()).rev() {
                    match a[i].cmp(&b[i]) {
                        Ordering::Equal => {}
                        ord => return ord,
                    }
                }
                Ordering::Equal
            }
            ord => ord,
        }
    }
    fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
        let n = a.len().max(b.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u64;
        for i in 0..n {
            let av = a.get(i).copied().unwrap_or(0) as u64;
            let bv = b.get(i).copied().unwrap_or(0) as u64;
            let s = av + bv + carry;
            out.push(s as u32);
            carry = s >> 32;
        }
        if carry != 0 {
            out.push(carry as u32);
        }
        out
    }
    fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(a.len());
        let mut borrow = 0i64;
        for i in 0..a.len() {
            let av = a[i] as i64;
            let bv = b.get(i).copied().unwrap_or(0) as i64;
            let mut d = av - bv - borrow;
            if d < 0 {
                d += 1i64 << 32;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(d as u32);
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }
    pub(crate) fn add(&self, o: &Self) -> Self {
        if self.neg == o.neg {
            let mut r = Self {
                neg: self.neg,
                limbs: Self::add_mag(&self.limbs, &o.limbs),
            };
            r.norm();
            r
        } else {
            match Self::cmp_mag(&self.limbs, &o.limbs) {
                Ordering::Equal => Self::zero(),
                Ordering::Greater => {
                    let mut r = Self {
                        neg: self.neg,
                        limbs: Self::sub_mag(&self.limbs, &o.limbs),
                    };
                    r.norm();
                    r
                }
                Ordering::Less => {
                    let mut r = Self {
                        neg: o.neg,
                        limbs: Self::sub_mag(&o.limbs, &self.limbs),
                    };
                    r.norm();
                    r
                }
            }
        }
    }
    pub(crate) fn sub(&self, o: &Self) -> Self {
        self.add(&o.neg())
    }
    pub(crate) fn mul(&self, o: &Self) -> Self {
        if self.is_zero() || o.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u32; self.limbs.len() + o.limbs.len()];
        for i in 0..self.limbs.len() {
            let av = self.limbs[i] as u64;
            let mut carry = 0u64;
            for j in 0..o.limbs.len() {
                let prod = av * (o.limbs[j] as u64) + (out[i + j] as u64) + carry;
                out[i + j] = prod as u32;
                carry = prod >> 32;
            }
            out[i + o.limbs.len()] = carry as u32;
        }
        let mut r = Self {
            neg: self.neg ^ o.neg,
            limbs: out,
        };
        r.norm();
        r
    }
    pub(crate) fn shl(&self, bits: usize) -> Self {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let word_shift = bits >> 5;
        let bit_shift = bits & 31;
        let mut out = vec![0u32; word_shift + self.limbs.len() + 1];
        if bit_shift == 0 {
            out[word_shift..word_shift + self.limbs.len()].copy_from_slice(&self.limbs);
        } else {
            let mut carry = 0u32;
            for (i, &l) in self.limbs.iter().enumerate() {
                out[word_shift + i] = (l << bit_shift) | carry;
                carry = l >> (32 - bit_shift);
            }
            out[word_shift + self.limbs.len()] = carry;
        }
        let mut r = Self {
            neg: self.neg,
            limbs: out,
        };
        r.norm();
        r
    }
    pub(crate) fn shr_mag(&self, bits: usize) -> Self {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let word_shift = bits >> 5;
        let bit_shift = bits & 31;
        if word_shift >= self.limbs.len() {
            return Self::zero();
        }
        let len = self.limbs.len() - word_shift;
        let mut out = vec![0u32; len];
        if bit_shift == 0 {
            out.copy_from_slice(&self.limbs[word_shift..]);
        } else {
            for i in 0..len {
                let lo = self.limbs[word_shift + i] >> bit_shift;
                let hi = if word_shift + i + 1 < self.limbs.len() {
                    self.limbs[word_shift + i + 1] << (32 - bit_shift)
                } else {
                    0
                };
                out[i] = lo | hi;
            }
        }
        let mut r = Self {
            neg: self.neg,
            limbs: out,
        };
        r.norm();
        r
    }
    fn div_rem_mag(a: &Self, b: &Self) -> (Self, Self) {
        assert!(!b.is_zero(), "BigInt division by zero");
        if Self::cmp_mag(&a.limbs, &b.limbs) == Ordering::Less {
            return (Self::zero(), a.abs());
        }
        if b.limbs.len() == 1 {
            let d = b.limbs[0] as u64;
            let mut q = vec![0u32; a.limbs.len()];
            let mut rem = 0u64;
            for i in (0..a.limbs.len()).rev() {
                let cur = (rem << 32) | (a.limbs[i] as u64);
                q[i] = (cur / d) as u32;
                rem = cur % d;
            }
            let mut qbi = Self {
                neg: false,
                limbs: q,
            };
            qbi.norm();
            return (qbi, Self::from_u64(rem));
        }
        let na = a.bit_len();
        let nb = b.bit_len();
        let mut rem = a.abs();
        let mut q = vec![0u32; ((na - nb) >> 5) + 1];
        for shift in (0..=(na - nb)).rev() {
            let shifted_b = b.abs().shl(shift);
            if Self::cmp_mag(&rem.limbs, &shifted_b.limbs) != Ordering::Less {
                rem = Self {
                    neg: false,
                    limbs: Self::sub_mag(&rem.limbs, &shifted_b.limbs),
                };
                rem.norm();
                q[shift >> 5] |= 1u32 << (shift & 31);
            }
        }
        let mut qbi = Self {
            neg: false,
            limbs: q,
        };
        qbi.norm();
        (qbi, rem)
    }
    fn div_rem(&self, b: &Self) -> (Self, Self) {
        let (mut q, mut r) = Self::div_rem_mag(self, b);
        q.neg = self.neg ^ b.neg;
        q.norm();
        r.neg = self.neg;
        r.norm();
        (q, r)
    }
    fn div_round(&self, d: &Self) -> Self {
        assert!(!d.is_zero(), "div_round by zero");
        let (n, d) = if d.is_neg() {
            (self.neg(), d.neg())
        } else {
            (self.clone(), d.clone())
        };
        let half = d.shr_mag(1);
        if !n.is_neg() {
            Self::div_rem_mag(&n.add(&half), &d).0
        } else {
            Self::div_rem_mag(&n.abs().add(&half), &d).0.neg()
        }
    }
    fn rem_u64(&self, d: u64) -> u64 {
        let mut rem = 0u128;
        let du = d as u128;
        for &l in self.limbs.iter().rev() {
            rem = ((rem << 32) | (l as u128)) % du;
        }
        rem as u64
    }
    fn isqrt(&self) -> Self {
        assert!(!self.is_neg());
        if self.is_zero() {
            return Self::zero();
        }
        let bl = self.bit_len();
        let mut x = Self::one().shl((bl + 1) / 2);
        loop {
            let (q, _) = Self::div_rem_mag(self, &x);
            let nx = x.add(&q).shr_mag(1);
            if nx >= x {
                return x;
            }
            x = nx;
        }
    }
    fn mod_add(a: &Self, b: &Self, m: &Self) -> Self {
        let s = a.add(b);
        if s >= *m { s.sub(m) } else { s }
    }
    fn mod_mul(a: &Self, b: &Self, m: &Self) -> Self {
        Self::div_rem_mag(&a.mul(b), m).1
    }
    fn mod_pow(base: &Self, exp: &Self, m: &Self) -> Self {
        let mut res = Self::one();
        let mut b = Self::div_rem_mag(base, m).1;
        let bits = exp.bit_len();
        for i in 0..bits {
            if exp.get_bit(i) {
                res = Self::mod_mul(&res, &b, m);
            }
            b = Self::mod_mul(&b, &b, m);
        }
        res
    }
    fn is_probable_prime(&self) -> bool {
        if self.is_neg() || *self < Self::from_u64(2) {
            return false;
        }
        let small = [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
        for &p in &small {
            let pb = Self::from_u64(p);
            if *self == pb {
                return true;
            }
            if self.rem_u64(p) == 0 {
                return false;
            }
        }
        let nm1 = self.sub(&Self::one());
        let mut d = nm1.clone();
        let mut s = 0usize;
        while d.is_even() {
            d = d.shr_mag(1);
            s += 1;
        }
        for &a in &small {
            let ab = Self::from_u64(a);
            if ab >= *self {
                continue;
            }
            let mut x = Self::mod_pow(&ab, &d, self);
            if x.is_one() || x == nm1 {
                continue;
            }
            let mut comp = true;
            for _ in 1..s {
                x = Self::mod_mul(&x, &x, self);
                if x == nm1 {
                    comp = false;
                    break;
                }
            }
            if comp {
                return false;
            }
        }
        true
    }
    fn mod_sqrt(a: &Self, p: &Self) -> Option<Self> {
        let a = Self::div_rem_mag(a, p).1;
        if a.is_zero() {
            return Some(Self::zero());
        }
        let pm1 = p.sub(&Self::one());
        let half = pm1.shr_mag(1);
        if !Self::mod_pow(&a, &half, p).is_one() {
            return None;
        }
        let mut q = pm1.clone();
        let mut s = 0usize;
        while q.is_even() {
            q = q.shr_mag(1);
            s += 1;
        }
        let mut z = Self::from_u64(2);
        while Self::mod_pow(&z, &half, p) != pm1 {
            z = z.add(&Self::one());
        }
        let mut m = s;
        let mut c = Self::mod_pow(&z, &q, p);
        let mut t = Self::mod_pow(&a, &q, p);
        let mut r = Self::mod_pow(&a, &q.add(&Self::one()).shr_mag(1), p);
        while !t.is_one() {
            let mut i = 1usize;
            let mut tt = Self::mod_mul(&t, &t, p);
            while !tt.is_one() {
                tt = Self::mod_mul(&tt, &tt, p);
                i += 1;
            }
            let exp = Self::one().shl(m - i - 1);
            let b = Self::mod_pow(&c, &exp, p);
            m = i;
            c = Self::mod_mul(&b, &b, p);
            t = Self::mod_mul(&t, &c, p);
            r = Self::mod_mul(&r, &b, p);
        }
        Some(r)
    }
}

impl Ord for BigInt {
    fn cmp(&self, o: &Self) -> Ordering {
        match (self.is_neg(), o.is_neg()) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => Self::cmp_mag(&self.limbs, &o.limbs),
            (true, true) => Self::cmp_mag(&o.limbs, &self.limbs),
        }
    }
}
impl PartialOrd for BigInt {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

// ----------------------------------------------------------------------------
// 2. Exact Arbitrary-Precision Rings: BigZRt2 & BigZOmega
// ----------------------------------------------------------------------------
#[derive(Clone, Debug, PartialEq, Eq)]
struct BigZRt2 {
    x: BigInt,
    y: BigInt,
}

impl BigZRt2 {
    fn new(x: BigInt, y: BigInt) -> Self {
        Self { x, y }
    }
    fn from_i64(x: i64, y: i64) -> Self {
        Self {
            x: BigInt::from_i64(x),
            y: BigInt::from_i64(y),
        }
    }
    fn sub(&self, o: &Self) -> Self {
        Self {
            x: self.x.sub(&o.x),
            y: self.y.sub(&o.y),
        }
    }
    fn mul(&self, o: &Self) -> Self {
        let xx = self.x.mul(&o.x);
        let yy2 = self.y.mul(&o.y).shl(1);
        let xy = self.x.mul(&o.y);
        let yx = self.y.mul(&o.x);
        Self {
            x: xx.add(&yy2),
            y: xy.add(&yx),
        }
    }
    fn bullet(&self) -> Self {
        Self {
            x: self.x.clone(),
            y: self.y.neg(),
        }
    }
    fn norm(&self) -> BigInt {
        self.x.mul(&self.x).sub(&self.y.mul(&self.y).shl(1))
    }
    fn is_nonneg(&self) -> bool {
        if !self.x.is_neg() && !self.y.is_neg() {
            return true;
        }
        if self.x.is_neg() && (self.y.is_neg() || self.y.is_zero()) {
            return false;
        }
        let x2 = self.x.mul(&self.x);
        let y2_2 = self.y.mul(&self.y).shl(1);
        if !self.x.is_neg() {
            x2 >= y2_2
        } else {
            y2_2 >= x2
        }
    }
    fn is_totally_nonneg(&self) -> bool {
        self.is_nonneg() && self.bullet().is_nonneg()
    }
    fn div_exact(&self, d: &Self) -> Option<Self> {
        let n = d.norm();
        if n.is_zero() {
            return None;
        }
        let num = self.mul(&d.bullet());
        let (qx, rx) = num.x.div_rem(&n);
        if !rx.is_zero() {
            return None;
        }
        let (qy, ry) = num.y.div_rem(&n);
        if !ry.is_zero() {
            return None;
        }
        Some(Self { x: qx, y: qy })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct BigZOmega {
    a: BigInt,
    b: BigInt,
    c: BigInt,
    d: BigInt,
}

impl BigZOmega {
    fn zero() -> Self {
        Self {
            a: BigInt::zero(),
            b: BigInt::zero(),
            c: BigInt::zero(),
            d: BigInt::zero(),
        }
    }
    fn one() -> Self {
        Self {
            a: BigInt::one(),
            b: BigInt::zero(),
            c: BigInt::zero(),
            d: BigInt::zero(),
        }
    }
    fn from_i64(a: i64, b: i64, c: i64, d: i64) -> Self {
        Self {
            a: BigInt::from_i64(a),
            b: BigInt::from_i64(b),
            c: BigInt::from_i64(c),
            d: BigInt::from_i64(d),
        }
    }
    fn from_zrt2(z: &BigZRt2) -> Self {
        Self {
            a: z.x.clone(),
            b: z.y.clone(),
            c: BigInt::zero(),
            d: z.y.neg(),
        }
    }
    fn add(&self, o: &Self) -> Self {
        Self {
            a: self.a.add(&o.a),
            b: self.b.add(&o.b),
            c: self.c.add(&o.c),
            d: self.d.add(&o.d),
        }
    }
    fn sub(&self, o: &Self) -> Self {
        Self {
            a: self.a.sub(&o.a),
            b: self.b.sub(&o.b),
            c: self.c.sub(&o.c),
            d: self.d.sub(&o.d),
        }
    }
    fn neg(&self) -> Self {
        Self {
            a: self.a.neg(),
            b: self.b.neg(),
            c: self.c.neg(),
            d: self.d.neg(),
        }
    }
    fn conj(&self) -> Self {
        Self {
            a: self.a.clone(),
            b: self.d.neg(),
            c: self.c.neg(),
            d: self.b.neg(),
        }
    }
    fn mul_omega(&self) -> Self {
        Self {
            a: self.d.neg(),
            b: self.a.clone(),
            c: self.b.clone(),
            d: self.c.clone(),
        }
    }
    fn mul_omega_pow(&self, k: u8) -> Self {
        let mut cur = self.clone();
        for _ in 0..(k & 7) {
            cur = cur.mul_omega();
        }
        cur
    }
    fn mul(&self, o: &Self) -> Self {
        Self {
            a: self
                .a
                .mul(&o.a)
                .sub(&self.b.mul(&o.d))
                .sub(&self.c.mul(&o.c))
                .sub(&self.d.mul(&o.b)),
            b: self
                .a
                .mul(&o.b)
                .add(&self.b.mul(&o.a))
                .sub(&self.c.mul(&o.d))
                .sub(&self.d.mul(&o.c)),
            c: self
                .a
                .mul(&o.c)
                .add(&self.b.mul(&o.b))
                .add(&self.c.mul(&o.a))
                .sub(&self.d.mul(&o.d)),
            d: self
                .a
                .mul(&o.d)
                .add(&self.b.mul(&o.c))
                .add(&self.c.mul(&o.b))
                .add(&self.d.mul(&o.a)),
        }
    }
    fn norm2_zrt2(&self) -> BigZRt2 {
        BigZRt2 {
            x: self
                .a
                .mul(&self.a)
                .add(&self.b.mul(&self.b))
                .add(&self.c.mul(&self.c))
                .add(&self.d.mul(&self.d)),
            y: self
                .a
                .mul(&self.b)
                .add(&self.b.mul(&self.c))
                .add(&self.c.mul(&self.d))
                .sub(&self.d.mul(&self.a)),
        }
    }
    fn div_rt2(&self) -> Option<Self> {
        let ac_even = ((self.a.low_u32() ^ self.c.low_u32()) & 1) == 0;
        let bd_even = ((self.b.low_u32() ^ self.d.low_u32()) & 1) == 0;
        if ac_even && bd_even {
            Some(Self {
                a: self.b.sub(&self.d).shr_mag(1),
                b: self.a.add(&self.c).shr_mag(1),
                c: self.b.add(&self.d).shr_mag(1),
                d: self.c.sub(&self.a).shr_mag(1),
            })
        } else {
            None
        }
    }
    fn div_rem(&self, b: &Self) -> (Self, Self) {
        let nb_rt2 = b.norm2_zrt2();
        let den = nb_rt2.norm();
        let num = self.mul(&b.conj()).mul(&Self::from_zrt2(&nb_rt2.bullet()));
        let q = Self {
            a: num.a.div_round(&den),
            b: num.b.div_round(&den),
            c: num.c.div_round(&den),
            d: num.d.div_round(&den),
        };
        let r = self.sub(&q.mul(b));
        (q, r)
    }
    fn gcd(mut a: Self, mut b: Self) -> Self {
        let zero = Self::zero();
        while b != zero {
            let (_, r) = a.div_rem(&b);
            a = b;
            b = r;
        }
        a
    }
}

fn solve_norm_equation_big(xi_orig: &BigZRt2) -> Option<BigZOmega> {
    if !xi_orig.is_totally_nonneg() {
        return None;
    }
    if xi_orig.x.is_zero() && xi_orig.y.is_zero() {
        return Some(BigZOmega::zero());
    }
    let mut xi = xi_orig.clone();
    let mut t = BigZOmega::one();

    let p2_pos = BigZRt2::from_i64(2, 1);
    let p2_neg = BigZRt2::from_i64(2, -1);
    let w2_pos = BigZOmega::from_i64(1, 1, 0, 0);
    let w2_neg = BigZOmega::from_i64(1, 0, 0, 1);
    loop {
        if let Some(q) = xi.div_exact(&p2_pos) {
            xi = q;
            t = t.mul(&w2_pos);
        } else if let Some(q) = xi.div_exact(&p2_neg) {
            xi = q;
            t = t.mul(&w2_neg);
        } else {
            break;
        }
    }

    let mut n_rem = xi.norm();
    if n_rem.is_zero() || n_rem.is_neg() {
        return None;
    }
    let mut odd_primes: Vec<BigInt> = Vec::new();
    let mut d = 3u64;
    while d <= 4000 {
        let d2 = BigInt::from_u64(d * d);
        if d2 > n_rem {
            break;
        }
        if n_rem.rem_u64(d) == 0 {
            let db = BigInt::from_u64(d);
            let mut cnt = 0u32;
            while n_rem.rem_u64(d) == 0 {
                n_rem = BigInt::div_rem_mag(&n_rem, &db).0;
                cnt += 1;
            }
            if d % 8 == 1 {
                for _ in 0..cnt {
                    odd_primes.push(db.clone());
                }
            } else {
                if cnt % 2 != 0 {
                    return None;
                }
                let d_sq = d * d;
                for _ in 0..(cnt / 2) {
                    if xi.x.rem_u64(d_sq) == 0 && xi.y.rem_u64(d_sq) == 0 {
                        let dsq_b = BigInt::from_u64(d_sq);
                        xi = BigZRt2::new(xi.x.div_rem(&dsq_b).0, xi.y.div_rem(&dsq_b).0);
                        t = t.mul(&BigZOmega {
                            a: db.clone(),
                            b: BigInt::zero(),
                            c: BigInt::zero(),
                            d: BigInt::zero(),
                        });
                    } else if d % 8 == 5 && xi.x.rem_u64(d) == 0 && xi.y.rem_u64(d) == 0 {
                        let r = BigInt::mod_sqrt(&BigInt::from_u64(d - 1), &db)?;
                        let gp = BigZOmega::gcd(
                            BigZOmega {
                                a: db.clone(),
                                b: BigInt::zero(),
                                c: BigInt::zero(),
                                d: BigInt::zero(),
                            },
                            BigZOmega {
                                a: r,
                                b: BigInt::zero(),
                                c: BigInt::one(),
                                d: BigInt::zero(),
                            },
                        );
                        if let Some(q) = xi.div_exact(&gp.norm2_zrt2()) {
                            xi = q;
                            t = t.mul(&gp);
                        } else {
                            return None;
                        }
                    } else {
                        return None;
                    }
                }
            }
        }
        d += 2;
    }
    if n_rem > BigInt::one() {
        if (n_rem.low_u32() & 7) != 1 || !n_rem.is_probable_prime() {
            return None;
        }
        odd_primes.push(n_rem);
    }

    for p in odd_primes {
        if xi.norm().is_one() {
            break;
        }
        let pm1 = p.sub(&BigInt::one());
        let pm2 = p.sub(&BigInt::from_u64(2));
        let r = BigInt::mod_sqrt(&pm1, &p)?;
        let s = BigInt::mod_sqrt(&BigInt::from_u64(2), &p)?;
        let s_inv = BigInt::mod_pow(&s, &pm2, &p);
        let xi_z = BigZOmega::from_zrt2(&xi);
        let mut factored = false;
        let r_opts = [r.clone(), p.sub(&r)];
        let s_opts = [s_inv.clone(), p.sub(&s_inv)];
        for r_sgn in &r_opts {
            for s_sgn in &s_opts {
                let wp = BigInt::mod_mul(&BigInt::mod_add(&BigInt::one(), r_sgn, &p), s_sgn, &p);
                let ideal = BigZOmega::gcd(
                    BigZOmega {
                        a: p.clone(),
                        b: BigInt::zero(),
                        c: BigInt::zero(),
                        d: BigInt::zero(),
                    },
                    BigZOmega {
                        a: wp,
                        b: BigInt::from_i64(-1),
                        c: BigInt::zero(),
                        d: BigInt::zero(),
                    },
                );
                let g = BigZOmega::gcd(xi_z.clone(), ideal);
                let g_n2 = g.norm2_zrt2();
                if g_n2.norm().abs() == p {
                    if let Some(q) = xi.div_exact(&g_n2) {
                        if q.is_totally_nonneg() {
                            xi = q;
                            t = t.mul(&g);
                            factored = true;
                            break;
                        }
                        let neg_gn2 = BigZRt2::new(g_n2.x.neg(), g_n2.y.neg());
                        if let Some(q2) = xi.div_exact(&neg_gn2) {
                            if q2.is_totally_nonneg() {
                                xi = q2;
                                t = t.mul(&g);
                                factored = true;
                                break;
                            }
                        }
                    }
                }
            }
            if factored {
                break;
            }
        }
        if !factored {
            return None;
        }
    }

    if !xi.norm().is_one() {
        return None;
    }
    let lam = BigZOmega::from_i64(1, 1, 0, -1);
    let lam_inv = BigZOmega::from_i64(-1, 1, 0, -1);
    let lam2 = BigZRt2::from_i64(3, 2);
    let lam2_inv = BigZRt2::from_i64(3, -2);
    let one_rt2 = BigZRt2::from_i64(1, 0);
    for _ in 0..256 {
        if xi == one_rt2 {
            break;
        }
        if !xi.y.is_neg() && !xi.y.is_zero() {
            xi = xi.mul(&lam2_inv);
            t = t.mul(&lam);
        } else if xi.y.is_neg() {
            xi = xi.mul(&lam2);
            t = t.mul(&lam_inv);
        } else {
            return None;
        }
    }
    if xi == one_rt2 && t.norm2_zrt2() == *xi_orig {
        Some(t)
    } else {
        None
    }
}

// ----------------------------------------------------------------------------
// 3. Q192 High-Precision Fixed-Point Constants + 4D-LLL Ross-Selinger GridSynth
// ----------------------------------------------------------------------------
const Q_BITS: usize = 192;

fn q_from_i64(v: i64) -> BigInt {
    BigInt::from_i64(v).shl(Q_BITS)
}
fn q_mul(a: &BigInt, b: &BigInt) -> BigInt {
    a.mul(b).shr_mag(Q_BITS)
}
fn q_div(a: &BigInt, b: &BigInt) -> BigInt {
    a.shl(Q_BITS).div_round(b)
}
fn q_to_f64(a: &BigInt) -> f64 {
    a.to_f64() * 2.0f64.powi(-(Q_BITS as i32))
}
fn f64_to_q192(v: f64) -> BigInt {
    if v == 0.0 {
        return BigInt::zero();
    }
    let neg = v < 0.0;
    let bits = v.abs().to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1023 - 52;
    let mant = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
    let shift = Q_BITS as i32 + exp;
    let mag = if shift >= 0 {
        BigInt::from_u64(mant).shl(shift as usize)
    } else {
        BigInt::from_u64(mant).shr_mag((-shift) as usize)
    };
    if neg { mag.neg() } else { mag }
}

fn q_sqrt2() -> BigInt {
    BigInt::from_u64(2).shl(2 * Q_BITS).isqrt()
}

fn q_inv_sqrt2(rt2: &BigInt) -> BigInt {
    rt2.shr_mag(1)
}

fn q_cos_sin(x: &BigInt) -> (BigInt, BigInt) {
    let guard = 24usize;
    let x_g = x.shl(guard);
    let x2_g = x_g.mul(&x_g).shr_mag(Q_BITS + guard);
    let mut cos_sum = BigInt::one().shl(Q_BITS + guard);
    let mut term = cos_sum.clone();
    let mut n = 1u64;
    loop {
        term = term.mul(&x2_g).shr_mag(Q_BITS + guard);
        let denom = BigInt::from_u64((2 * n - 1) * (2 * n));
        term = term.div_rem(&denom).0;
        if term.is_zero() {
            break;
        }
        if (n & 1) == 1 {
            cos_sum = cos_sum.sub(&term);
        } else {
            cos_sum = cos_sum.add(&term);
        }
        n += 1;
    }
    let mut sin_sum = x_g.clone();
    let mut term_s = x_g;
    n = 1;
    loop {
        term_s = term_s.mul(&x2_g).shr_mag(Q_BITS + guard);
        let denom = BigInt::from_u64((2 * n) * (2 * n + 1));
        term_s = term_s.div_rem(&denom).0;
        if term_s.is_zero() {
            break;
        }
        if (n & 1) == 1 {
            sin_sum = sin_sum.sub(&term_s);
        } else {
            sin_sum = sin_sum.add(&term_s);
        }
        n += 1;
    }
    (cos_sum.shr_mag(guard), sin_sum.shr_mag(guard))
}

fn zomega_to_q192(u: &BigZOmega, inv_rt2: &BigInt) -> (BigInt, BigInt) {
    let ux = u.a.shl(Q_BITS).add(&u.b.sub(&u.d).mul(inv_rt2));
    let uy = u.c.shl(Q_BITS).add(&u.b.add(&u.d).mul(inv_rt2));
    (ux, uy)
}

fn zomega_proj_dist_q192(
    u: &BigZOmega,
    t: &BigZOmega,
    k: i32,
    ct: &BigInt,
    st: &BigInt,
    inv_rt2: &BigInt,
    rt2: &BigInt,
) -> f64 {
    let r_q = if (k & 1) == 0 {
        BigInt::one().shl(Q_BITS + (k / 2) as usize)
    } else {
        rt2.shl((k / 2) as usize)
    };
    let (ux, uy) = zomega_to_q192(u, inv_rt2);
    let (tx, ty) = zomega_to_q192(t, inv_rt2);
    let proj = q_mul(&ux, ct).add(&q_mul(&uy, st));
    let (ux_s, uy_s) = if proj.is_neg() {
        (ux.neg(), uy.neg())
    } else {
        (ux, uy)
    };
    let dx = ux_s.sub(&q_mul(&r_q, ct));
    let dy = uy_s.sub(&q_mul(&r_q, st));
    let num_q = q_mul(&dx, &dx)
        .add(&q_mul(&dy, &dy))
        .add(&q_mul(&tx, &tx))
        .add(&q_mul(&ty, &ty));
    let d2_f = q_to_f64(&num_q) * 2.0f64.powi(-k);
    d2_f.max(0.0).sqrt()
}

fn lll_reduce_4x4_q192(cols: &[[BigInt; 4]; 4]) -> ([[BigInt; 4]; 4], [[BigInt; 4]; 4]) {
    let mut b = cols.clone();
    let mut u: [[BigInt; 4]; 4] = std::array::from_fn(|i| {
        std::array::from_fn(|j| if i == j { BigInt::one() } else { BigInt::zero() })
    });
    let dot_q = |x: &[BigInt; 4], y: &[BigInt; 4]| -> BigInt {
        let mut s = BigInt::zero();
        for r in 0..4 {
            s = s.add(&q_mul(&x[r], &y[r]));
        }
        s
    };

    let compute_gs = |b: &[[BigInt; 4]; 4]| -> ([[BigInt; 4]; 4], [[BigInt; 4]; 4], [BigInt; 4]) {
        let mut bstar = b.clone();
        let mut mu: [[BigInt; 4]; 4] =
            std::array::from_fn(|_| std::array::from_fn(|_| BigInt::zero()));
        let mut bnorm: [BigInt; 4] = std::array::from_fn(|_| BigInt::zero());
        for i in 0..4 {
            let mut v = b[i].clone();
            for j in 0..i {
                if !bnorm[j].is_zero() {
                    let mij = q_div(&dot_q(&b[i], &bstar[j]), &bnorm[j]);
                    for r in 0..4 {
                        v[r] = v[r].sub(&q_mul(&mij, &bstar[j][r]));
                    }
                    mu[i][j] = mij;
                }
            }
            bnorm[i] = dot_q(&v, &v);
            bstar[i] = v;
        }
        (bstar, mu, bnorm)
    };

    let (mut _bstar, mut mu, mut bnorm) = compute_gs(&b);
    let delta_den = BigInt::from_u64(4);
    let mut k = 1usize;
    let mut iters = 0usize;
    while k < 4 && iters < 2000 {
        iters += 1;
        for j in (0..k).rev() {
            let q_int = mu[k][j].div_round(&BigInt::one().shl(Q_BITS));
            if !q_int.is_zero() {
                for r in 0..4 {
                    b[k][r] = b[k][r].sub(&b[j][r].mul(&q_int));
                    u[r][k] = u[r][k].sub(&u[r][j].mul(&q_int));
                }
                let gs = compute_gs(&b);
                _bstar = gs.0;
                mu = gs.1;
                bnorm = gs.2;
            }
        }
        let lhs = bnorm[k].mul(&delta_den);
        let mu2 = q_mul(&mu[k][k - 1], &mu[k][k - 1]);
        let rhs_scale = q_from_i64(3).sub(&mu2.mul(&delta_den));
        let rhs = q_mul(&rhs_scale, &bnorm[k - 1]);
        if lhs < rhs {
            b.swap(k, k - 1);
            for r in 0..4 {
                u[r].swap(k, k - 1);
            }
            let gs = compute_gs(&b);
            _bstar = gs.0;
            mu = gs.1;
            bnorm = gs.2;
            if k > 1 {
                k -= 1;
            }
        } else {
            k += 1;
        }
    }
    (b, u)
}

fn solve_4x4_q192(b: &[[BigInt; 4]; 4], rhs: &[BigInt; 4]) -> [BigInt; 4] {
    let mut mat: [[BigInt; 5]; 4] = std::array::from_fn(|r| {
        [
            b[0][r].clone(),
            b[1][r].clone(),
            b[2][r].clone(),
            b[3][r].clone(),
            rhs[r].clone(),
        ]
    });
    for col in 0..4 {
        let mut piv = col;
        for r in (col + 1)..4 {
            if mat[r][col].abs() > mat[piv][col].abs() {
                piv = r;
            }
        }
        if piv != col {
            mat.swap(col, piv);
        }
        let diag = mat[col][col].clone();
        for c in col..5 {
            mat[col][c] = q_div(&mat[col][c], &diag);
        }
        for r in 0..4 {
            if r == col {
                continue;
            }
            let f = mat[r][col].clone();
            if f.is_zero() {
                continue;
            }
            for c in col..5 {
                mat[r][c] = mat[r][c].sub(&q_mul(&f, &mat[col][c]));
            }
        }
    }
    [
        mat[0][4].clone(),
        mat[1][4].clone(),
        mat[2][4].clone(),
        mat[3][4].clone(),
    ]
}

fn enum_sphere_4d(b: &[[f64; 4]; 4], r0: &[f64; 4], rad2: f64) -> Vec<[i64; 4]> {
    let mut bstar = [[0.0f64; 4]; 4];
    let mut mu = [[0.0f64; 4]; 4];
    let mut bnorm = [0.0f64; 4];
    for i in 0..4 {
        let mut v = b[i];
        for j in 0..i {
            let dot: f64 = (0..4).map(|r| b[i][r] * bstar[j][r]).sum();
            mu[i][j] = dot / bnorm[j];
            for r in 0..4 {
                v[r] -= mu[i][j] * bstar[j][r];
            }
        }
        bnorm[i] = (0..4).map(|r| v[r] * v[r]).sum();
        bstar[i] = v;
    }
    let mut y = [0.0f64; 4];
    for j in 0..4 {
        let dot: f64 = (0..4).map(|r| r0[r] * bstar[j][r]).sum();
        y[j] = dot / bnorm[j];
    }

    let mut out = Vec::new();
    let mut dz = [0i64; 4];
    fn dfs(
        lvl: isize,
        rem_r2: f64,
        y: &[f64; 4],
        mu: &[[f64; 4]; 4],
        bnorm: &[f64; 4],
        dz: &mut [i64; 4],
        out: &mut Vec<[i64; 4]>,
    ) {
        if lvl < 0 {
            out.push(*dz);
            return;
        }
        let k = lvl as usize;
        let mut center = y[k];
        for j in (k + 1)..4 {
            center -= mu[j][k] * (dz[j] as f64);
        }
        let span = (rem_r2 / bnorm[k]).max(0.0).sqrt();
        let lo = (center - span).ceil() as i64;
        let hi = (center + span).floor() as i64;
        let mut cand: Vec<i64> = (lo..=hi).collect();
        cand.sort_by(|a, b| {
            ((*a as f64 - center).abs())
                .partial_cmp(&(*b as f64 - center).abs())
                .unwrap_or(Ordering::Equal)
        });
        for c in cand {
            let diff = (c as f64) - center;
            let cost = diff * diff * bnorm[k];
            if cost <= rem_r2 + 1e-12 {
                dz[k] = c;
                dfs(lvl - 1, rem_r2 - cost, y, mu, bnorm, dz, out);
            }
        }
    }
    dfs(3, rad2, &y, &mu, &bnorm, &mut dz, &mut out);
    out
}

// ----------------------------------------------------------------------------
// 4. Exact BigZOmega KMM Synthesis & Verification
// ----------------------------------------------------------------------------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Synth1Q {
    H,
    Rz(u8), // k * pi/4 mod 2*pi
}

fn peephole_1q(seq: &[Synth1Q]) -> Vec<Synth1Q> {
    let mut out: Vec<Synth1Q> = Vec::with_capacity(seq.len());
    for &g in seq {
        match g {
            Synth1Q::Rz(k) => {
                let km = k & 7;
                if km == 0 {
                    continue;
                }
                if let Some(Synth1Q::Rz(pk)) = out.last_mut() {
                    let s = (*pk + km) & 7;
                    if s == 0 {
                        out.pop();
                    } else {
                        *pk = s;
                    }
                } else {
                    out.push(Synth1Q::Rz(km));
                }
            }
            Synth1Q::H => {
                if matches!(out.last(), Some(Synth1Q::H)) {
                    out.pop();
                } else {
                    out.push(Synth1Q::H);
                }
            }
        }
    }
    out
}

fn sde_rt2_of_big(u: &BigZOmega, k: i32) -> i32 {
    let mut z = u.norm2_zrt2();
    if z.x.is_zero() && z.y.is_zero() {
        return -1;
    }
    let mut s = 2 * k;
    while z.x.is_even() {
        z = BigZRt2::new(z.y, z.x.shr_mag(1));
        s -= 1;
    }
    s
}

fn kmm_exact_synth_big(mut u: BigZOmega, mut t: BigZOmega, mut k: i32) -> Vec<Synth1Q> {
    let mut left_ops: Vec<Synth1Q> = Vec::new();
    let mut det_r: u8 = 0;
    while k > 0 {
        if let (Some(u2), Some(t2)) = (u.div_rt2(), t.div_rt2()) {
            u = u2;
            t = t2;
            k -= 1;
        } else {
            break;
        }
    }
    while k > 0 {
        let cur_sde = sde_rt2_of_big(&u, k);
        let mut best: Option<(u8, BigZOmega, BigZOmega, i32, i32)> = None;
        for m in 0..4u8 {
            let tm = t.mul_omega_pow((8 - m) & 7);
            let mut nu = u.add(&tm);
            let mut nt = u.sub(&tm);
            let mut nk = k + 1;
            while nk > 0 {
                if let (Some(nu2), Some(nt2)) = (nu.div_rt2(), nt.div_rt2()) {
                    nu = nu2;
                    nt = nt2;
                    nk -= 1;
                } else {
                    break;
                }
            }
            let nsde = sde_rt2_of_big(&nu, nk);
            if nk < k || nsde < cur_sde {
                if best
                    .as_ref()
                    .map_or(true, |&(_, _, _, bk, bsde)| (nsde, nk) < (bsde, bk))
                {
                    best = Some((m, nu, nt, nk, nsde));
                }
            }
        }
        let (m, nu, nt, nk, _) = best.expect("KMM sde reduction guaranteed");
        det_r = (det_r + 4 + (8 - (m & 7))) & 7;
        if m != 0 {
            left_ops.push(Synth1Q::Rz(m));
        }
        left_ops.push(Synth1Q::H);
        u = nu;
        t = nt;
        k = nk;
    }
    let omega_idx = |z: &BigZOmega| -> u8 {
        let mut cur = BigZOmega::one();
        for p in 0..8u8 {
            if cur == *z {
                return p;
            }
            cur = cur.mul_omega();
        }
        panic!("expected unit omega^p in KMM base case");
    };
    let mut seq: Vec<Synth1Q> = Vec::new();
    if t == BigZOmega::zero() {
        let p = omega_idx(&u);
        let rz_k = (det_r + 16 - ((2 * p) & 7)) & 7;
        if rz_k != 0 {
            seq.push(Synth1Q::Rz(rz_k));
        }
    } else {
        let p = omega_idx(&t);
        let rz_k = (4 + det_r + 16 - ((2 * p) & 7)) & 7;
        if rz_k != 0 {
            seq.push(Synth1Q::Rz(rz_k));
        }
        seq.push(Synth1Q::H);
        seq.push(Synth1Q::Rz(4));
        seq.push(Synth1Q::H);
    }
    for &op in left_ops.iter().rev() {
        seq.push(op);
    }
    peephole_1q(&seq)
}

fn eval_1q_exact_big(seq: &[Synth1Q]) -> (BigZOmega, BigZOmega, BigZOmega, BigZOmega, i32) {
    let (mut m00, mut m01, mut m10, mut m11) = (
        BigZOmega::one(),
        BigZOmega::zero(),
        BigZOmega::zero(),
        BigZOmega::one(),
    );
    let mut k = 0i32;
    for &g in seq {
        match g {
            Synth1Q::H => {
                let n00 = m00.add(&m10);
                let n01 = m01.add(&m11);
                let n10 = m00.sub(&m10);
                let n11 = m01.sub(&m11);
                m00 = n00;
                m01 = n01;
                m10 = n10;
                m11 = n11;
                k += 1;
                while k > 0 {
                    if let (Some(a), Some(b), Some(c), Some(d)) =
                        (m00.div_rt2(), m01.div_rt2(), m10.div_rt2(), m11.div_rt2())
                    {
                        m00 = a;
                        m01 = b;
                        m10 = c;
                        m11 = d;
                        k -= 1;
                    } else {
                        break;
                    }
                }
            }
            Synth1Q::Rz(rk) => {
                m10 = m10.mul_omega_pow(rk);
                m11 = m11.mul_omega_pow(rk);
            }
        }
    }
    (m00, m01, m10, m11, k)
}

fn verify_kmm_exact_big(seq: &[Synth1Q], u: &BigZOmega, t: &BigZOmega, k: i32) -> bool {
    let (mut m00, mut m01, mut m10, mut m11, mut km) = eval_1q_exact_big(seq);
    let (mut u2, mut t2, mut ku) = (u.clone(), t.clone(), k);
    let rt2_zo = BigZOmega::from_i64(0, 1, 0, -1);
    while km < ku {
        m00 = m00.mul(&rt2_zo);
        m01 = m01.mul(&rt2_zo);
        m10 = m10.mul(&rt2_zo);
        m11 = m11.mul(&rt2_zo);
        km += 1;
    }
    while ku < km {
        u2 = u2.mul(&rt2_zo);
        t2 = t2.mul(&rt2_zo);
        ku += 1;
    }
    let e00 = u2.clone();
    let e01 = t2.conj().neg();
    let e10 = t2.clone();
    let e11 = u2.conj();
    for p in 0..8u8 {
        if m00 == e00.mul_omega_pow(p)
            && m01 == e01.mul_omega_pow(p)
            && m10 == e10.mul_omega_pow(p)
            && m11 == e11.mul_omega_pow(p)
        {
            return true;
        }
    }
    false
}

fn synth_1q_to_gate_ops(qubit: usize, seq: &[Synth1Q]) -> Vec<GateOp> {
    let mut out = Vec::with_capacity(seq.len());
    for &g in seq {
        match g {
            Synth1Q::H => out.push(GateOp::H(qubit)),
            Synth1Q::Rz(k) => match k & 7 {
                0 => {}
                1 => out.push(GateOp::T(qubit)),
                2 => out.push(GateOp::S(qubit)),
                3 => {
                    out.push(GateOp::S(qubit));
                    out.push(GateOp::T(qubit));
                }
                4 => out.push(GateOp::Z(qubit)),
                5 => {
                    out.push(GateOp::Z(qubit));
                    out.push(GateOp::T(qubit));
                }
                6 => out.push(GateOp::Sdg(qubit)),
                7 => out.push(GateOp::Tdg(qubit)),
                _ => unreachable!(),
            },
        }
    }
    out
}

fn count_t_1q(seq: &[Synth1Q]) -> usize {
    seq.iter()
        .filter(|g| matches!(g, Synth1Q::Rz(k) if (k & 1) == 1))
        .count()
}

fn synth_rz_lll_internal(
    theta_rad: f64,
    eps: f64,
    rt2: &BigInt,
    inv_rt2: &BigInt,
) -> Result<(Vec<Synth1Q>, f64, i32, usize, bool), QasmError> {
    if !theta_rad.is_finite() || !eps.is_finite() || eps < 1e-25 || eps >= 0.5 {
        return Err(QasmError::NonFiniteAngle {
            kernel: "<gridsynth>".to_string(),
            detail: format!("invalid angle={theta_rad} or eps={eps} (expected 1e-25 <= eps < 0.5)"),
        });
    }
    let norm_theta = theta_rad.rem_euclid(2.0 * PI);
    let q_pi4 = (norm_theta / (PI * 0.25)).round();
    if (norm_theta - q_pi4 * PI * 0.25).abs() <= eps.min(1e-11) {
        let km = (q_pi4 as i64).rem_euclid(8) as u8;
        let seq = if km == 0 {
            Vec::new()
        } else {
            vec![Synth1Q::Rz(km)]
        };
        let tc = count_t_1q(&seq);
        return Ok((seq, 0.0, 0, tc, true));
    }
    // Fold angle into (-pi, pi] for fastest Taylor convergence in q_cos_sin
    let folded = if norm_theta > PI {
        norm_theta - 2.0 * PI
    } else {
        norm_theta
    };
    let theta_q = f64_to_q192(folded);
    let neg_half = theta_q.neg().shr_mag(1);
    let (ct, st) = q_cos_sin(&neg_half);

    let eps_q = f64_to_q192(eps);
    let eps2_half = q_mul(&eps_q, &eps_q).shr_mag(1);
    let eps2_quarter = eps2_half.shr_mag(1);
    if eps_q.is_zero() || eps2_quarter.is_zero() {
        return Err(QasmError::NonFiniteAngle {
            kernel: "<gridsynth>".to_string(),
            detail: format!("eps={eps} underflows Q192 fixed-point precision"),
        });
    }

    let k_start = ((1.5 * (1.0 / eps).log2()).ceil() as i32 + 1).max(6);
    let mut best: Option<(Vec<Synth1Q>, f64, i32, usize, bool)> = None;

    for k in k_start..=(k_start + 18) {
        let r_q = if (k & 1) == 0 {
            BigInt::one().shl(Q_BITS + (k / 2) as usize)
        } else {
            rt2.shl((k / 2) as usize)
        };
        let two_k = BigInt::one().shl(k as usize);
        let w1 = q_mul(&r_q, &eps2_quarter);
        let w2 = q_mul(&r_q, &eps_q);
        if w1.is_zero() || w2.is_zero() || r_q.is_zero() {
            return Err(QasmError::NonFiniteAngle {
                kernel: "<gridsynth>".to_string(),
                detail: format!("eps={eps} lattice scaling underflow at k={k}"),
            });
        }
        let one_q = BigInt::one().shl(Q_BITS);
        let inv_w1 = q_div(&one_q, &w1);
        let inv_w2 = q_div(&one_q, &w2);
        let inv_r = q_div(&one_q, &r_q);

        let s = inv_rt2.clone();
        let raw_vecs: [[BigInt; 4]; 4] = [
            [one_q.clone(), BigInt::zero(), one_q.clone(), BigInt::zero()],
            [s.clone(), s.clone(), s.neg(), s.clone()],
            [BigInt::zero(), one_q.clone(), BigInt::zero(), one_q.neg()],
            [s.neg(), s.clone(), s.clone(), s.clone()],
        ];
        let cols: [[BigInt; 4]; 4] = std::array::from_fn(|j| {
            let (ux, uy, uxb, uyb) = (
                &raw_vecs[j][0],
                &raw_vecs[j][1],
                &raw_vecs[j][2],
                &raw_vecs[j][3],
            );
            let v0 = q_mul(ux, &ct).add(&q_mul(uy, &st));
            let v1 = q_mul(uy, &ct).sub(&q_mul(ux, &st));
            [
                q_mul(&v0, &inv_w1),
                q_mul(&v1, &inv_w2),
                q_mul(uxb, &inv_r),
                q_mul(uyb, &inv_r),
            ]
        });

        let (b_red, u_mat) = lll_reduce_4x4_q192(&cols);

        let t0 = q_div(&one_q.sub(&eps2_quarter), &eps2_quarter);
        let target_vec = [t0, BigInt::zero(), BigInt::zero(), BigInt::zero()];
        let x_real = solve_4x4_q192(&b_red, &target_vec);
        let z0: [BigInt; 4] = std::array::from_fn(|i| x_real[i].div_round(&one_q));

        let mut r0_q = target_vec;
        for j in 0..4 {
            for r in 0..4 {
                r0_q[r] = r0_q[r].sub(&b_red[j][r].mul(&z0[j]));
            }
        }
        let b_f64: [[f64; 4]; 4] =
            std::array::from_fn(|j| std::array::from_fn(|r| q_to_f64(&b_red[j][r])));
        let r0_f64: [f64; 4] = std::array::from_fn(|r| q_to_f64(&r0_q[r]));

        let dz_list = enum_sphere_4d(&b_f64, &r0_f64, 3.25);
        let min_proj = q_mul(&r_q, &one_q.sub(&eps2_half));
        let mut found = 0usize;

        for dz in dz_list {
            let z: [BigInt; 4] = std::array::from_fn(|i| z0[i].add(&BigInt::from_i64(dz[i])));
            let mut coords: [BigInt; 4] = std::array::from_fn(|_| BigInt::zero());
            for r in 0..4 {
                for j in 0..4 {
                    coords[r] = coords[r].add(&u_mat[r][j].mul(&z[j]));
                }
            }
            let u = BigZOmega {
                a: coords[0].clone(),
                b: coords[1].clone(),
                c: coords[2].clone(),
                d: coords[3].clone(),
            };
            let (ux, uy) = zomega_to_q192(&u, inv_rt2);
            let proj = q_mul(&ux, &ct).add(&q_mul(&uy, &st));
            if proj < min_proj {
                continue;
            }
            let xi = BigZRt2::new(two_k.clone(), BigInt::zero()).sub(&u.norm2_zrt2());
            if !xi.is_totally_nonneg() {
                continue;
            }
            if let Some(t) = solve_norm_equation_big(&xi) {
                let err = zomega_proj_dist_q192(&u, &t, k, &ct, &st, inv_rt2, rt2);
                if err <= eps {
                    let seq = kmm_exact_synth_big(u.clone(), t.clone(), k);
                    let kmm_ok = verify_kmm_exact_big(&seq, &u, &t, k);
                    if !kmm_ok {
                        return Err(QasmError::Validation(
                            "internal GridSynth BigZOmega KMM exact verification failed".to_string(),
                        ));
                    }
                    let tc = count_t_1q(&seq);
                    found += 1;
                    if best.as_ref().map_or(true, |&(_, _, _, bt, _)| tc < bt) {
                        best = Some((seq, err, k, tc, kmm_ok));
                    }
                    if found >= 3 {
                        break;
                    }
                }
            }
        }
        if best.is_some() {
            break;
        }
    }

    best.ok_or_else(|| QasmError::Validation(format!(
        "Ross-Selinger BigInt GridSynth could not synthesize Rz({theta_rad}) to eps={eps}"
    )))
}

#[derive(Debug, Clone)]
pub struct GridSynthResult {
    pub ops: Vec<GateOp>,
    pub proj_dist: f64,
    pub k_exp: i32,
    pub t_count: usize,
    pub exact_kmm_verified: bool,
}

#[derive(Debug, Clone)]
pub struct CircuitSynthReport {
    pub rotations_synthesized: usize,
    pub unique_angles_synthesized: usize,
    pub total_t_count: usize,
    pub max_proj_dist: f64,
    pub all_kmm_verified: bool,
}

/// Synthesizes a single `Rz(theta)` rotation on `qubit` into an exact Clifford+T gate sequence
/// within projective distance `<= eps`, verified algebraically in `Z[omega]`.
pub fn synthesize_rz_clifford_t(
    qubit: usize,
    theta: f64,
    eps: f64,
) -> Result<GridSynthResult, QasmError> {
    let rt2 = q_sqrt2();
    let inv_rt2 = q_inv_sqrt2(&rt2);
    let (seq, proj_dist, k_exp, t_count, exact_kmm_verified) =
        synth_rz_lll_internal(theta, eps, &rt2, &inv_rt2)?;
    let ops = synth_1q_to_gate_ops(qubit, &seq);
    Ok(GridSynthResult {
        ops,
        proj_dist,
        k_exp,
        t_count,
        exact_kmm_verified,
    })
}

/// Synthesizes all continuous concrete 1-qubit rotations in `circuit` to Clifford+T via
/// arbitrary-precision Ross-Selinger `Z[omega]` GridSynth (with angle caching & adjoint reuse),
/// returning BOTH the pre-ZX synthesized circuit (`raw_ct`) and the post-ZX optimized circuit
/// (`opt_ct`) so `--verify-equiv` can run a non-tautological exact Feynman Path-Sum equivalence
/// proof across `raw_ct -> opt_ct`.
pub fn synthesize_circuit_clifford_t_with_raw(
    circuit: &QuantumCircuit,
    eps: f64,
) -> Result<(QuantumCircuit, QuantumCircuit, CircuitSynthReport), QasmError> {
    let rt2 = q_sqrt2();
    let inv_rt2 = q_inv_sqrt2(&rt2);
    let mut cache: HashMap<u64, (Vec<Synth1Q>, f64, bool)> = HashMap::new();
    let mut out_ops: Vec<GateOp> = Vec::with_capacity(circuit.ops.len() * 4);
    let mut rotations_synthesized = 0usize;
    let mut max_proj_dist = 0.0f64;
    let mut all_kmm_verified = true;

    let synth_cached = |theta: f64,
                        cache: &mut HashMap<u64, (Vec<Synth1Q>, f64, bool)>|
     -> Result<(Vec<Synth1Q>, f64, bool), QasmError> {
        let norm = theta.rem_euclid(2.0 * PI);
        let key = norm.to_bits();
        if let Some(hit) = cache.get(&key) {
            return Ok(hit.clone());
        }
        // Check if negated angle (-theta mod 2pi) is already cached -> take exact adjoint!
        let neg_norm = (2.0 * PI - norm).rem_euclid(2.0 * PI);
        let neg_key = neg_norm.to_bits();
        if let Some((neg_seq, err, ok)) = cache.get(&neg_key) {
            let adj: Vec<Synth1Q> = neg_seq
                .iter()
                .rev()
                .map(|&g| match g {
                    Synth1Q::H => Synth1Q::H,
                    Synth1Q::Rz(k) => Synth1Q::Rz((8 - (k & 7)) & 7),
                })
                .collect();
            let val = (adj, *err, *ok);
            cache.insert(key, val.clone());
            return Ok(val);
        }
        let (seq, err, _k, _tc, ok) = synth_rz_lll_internal(norm, eps, &rt2, &inv_rt2)?;
        let val = (seq, err, ok);
        cache.insert(key, val.clone());
        Ok(val)
    };

    let get_concrete = |ang: &AngleValue| -> Result<f64, QasmError> {
        ang.as_concrete().ok_or_else(|| QasmError::Unsupported {
            kernel: circuit.name.clone(),
            detail: "Clifford+T GridSynth requires concrete bound rotation angles (bind parameters first)".to_string(),
        })
    };

    for op in &circuit.ops {
        match op {
            GateOp::Rz(q, ang) => {
                let theta = get_concrete(ang)?;
                let (seq, err, ok) = synth_cached(theta, &mut cache)?;
                rotations_synthesized += 1;
                max_proj_dist = max_proj_dist.max(err);
                all_kmm_verified &= ok;
                out_ops.extend(synth_1q_to_gate_ops(*q, &seq));
            }
            GateOp::Rx(q, ang) => {
                let theta = get_concrete(ang)?;
                let (seq, err, ok) = synth_cached(theta, &mut cache)?;
                rotations_synthesized += 1;
                max_proj_dist = max_proj_dist.max(err);
                all_kmm_verified &= ok;
                out_ops.push(GateOp::H(*q));
                out_ops.extend(synth_1q_to_gate_ops(*q, &seq));
                out_ops.push(GateOp::H(*q));
            }
            GateOp::Ry(q, ang) => {
                let theta = get_concrete(ang)?;
                let (seq, err, ok) = synth_cached(theta, &mut cache)?;
                rotations_synthesized += 1;
                max_proj_dist = max_proj_dist.max(err);
                all_kmm_verified &= ok;
                out_ops.push(GateOp::Sdg(*q));
                out_ops.push(GateOp::H(*q));
                out_ops.extend(synth_1q_to_gate_ops(*q, &seq));
                out_ops.push(GateOp::H(*q));
                out_ops.push(GateOp::S(*q));
            }
            other => out_ops.push(other.clone()),
        }
    }

    let raw_ct = QuantumCircuit {
        name: circuit.name.clone(),
        num_qubits: circuit.num_qubits,
        num_cbits: circuit.num_cbits,
        params: Vec::new(),
        ops: out_ops,
        measure_all: circuit.measure_all,
    };
    let opt_ct = crate::optimize_circuit_clifford_t(&raw_ct);
    let est = crate::estimate_resources(&opt_ct);
    Ok((
        raw_ct,
        opt_ct,
        CircuitSynthReport {
            rotations_synthesized,
            unique_angles_synthesized: cache.len(),
            total_t_count: est.t_count,
            max_proj_dist,
            all_kmm_verified,
        },
    ))
}

/// Synthesizes all continuous concrete 1-qubit rotations in `circuit` to Clifford+T via
/// arbitrary-precision Ross-Selinger `Z[omega]` GridSynth (with angle caching & adjoint reuse).
/// Rejects unbound symbolic parameters.
pub fn synthesize_circuit_clifford_t(
    circuit: &QuantumCircuit,
    eps: f64,
) -> Result<(QuantumCircuit, CircuitSynthReport), QasmError> {
    let (_raw_ct, opt_ct, rep) = synthesize_circuit_clifford_t_with_raw(circuit, eps)?;
    Ok((opt_ct, rep))
}
