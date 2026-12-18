use std::f64::consts::PI;

use crate::zx_graph::{CtGate, ct_t_count, zx_graph_optimize_clifford_t};
use crate::{AngleValue, GateOp, QasmError, QuantumCircuit, SymbolicAngle};

#[derive(Clone, Debug, PartialEq)]
enum ZxAngle {
    PiQuarter(i32), // exact k * (pi/4) mod 8
    Rad(f64),       // general concrete angle in [0, 2*pi)
    Sym(SymbolicAngle),
}

impl ZxAngle {
    fn from_value(v: &AngleValue) -> Result<Self, QasmError> {
        match v {
            AngleValue::Concrete(theta) => Self::from_rad(*theta),
            AngleValue::Symbolic(s) => {
                if let Some(theta) = s.try_eval(&std::collections::HashMap::new()) {
                    Self::from_rad(theta)
                } else {
                    Ok(ZxAngle::Sym(s.clone()))
                }
            }
        }
    }

    fn from_rad(theta: f64) -> Result<Self, QasmError> {
        if !theta.is_finite() {
            return Err(QasmError::NonFiniteAngle {
                kernel: "<zx_opt>".to_string(),
                detail: format!("non-finite gate angle `{theta}`"),
            });
        }
        let two_pi = 2.0 * PI;
        let t = theta.rem_euclid(two_pi);
        let q = (t / (PI * 0.25)).round();
        if (t - q * PI * 0.25).abs() < 1e-11 {
            Ok(ZxAngle::PiQuarter((q as i32).rem_euclid(8)))
        } else {
            Ok(ZxAngle::Rad(t))
        }
    }

    fn is_zero(&self) -> bool {
        match self {
            ZxAngle::PiQuarter(k) => k.rem_euclid(8) == 0,
            ZxAngle::Rad(r) => *r < 1e-11 || (2.0 * PI - *r).abs() < 1e-11,
            ZxAngle::Sym(_) => false,
        }
    }

    fn as_rad_opt(&self) -> Option<f64> {
        match self {
            ZxAngle::PiQuarter(k) => Some((*k as f64) * (PI * 0.25)),
            ZxAngle::Rad(r) => Some(*r),
            ZxAngle::Sym(_) => None,
        }
    }

    fn try_add(&self, other: &Self) -> Option<Self> {
        match (self, other) {
            (ZxAngle::PiQuarter(a), ZxAngle::PiQuarter(b)) => {
                Some(ZxAngle::PiQuarter((a + b).rem_euclid(8)))
            }
            (ZxAngle::Sym(a), ZxAngle::Sym(b)) => {
                if matches!(a, SymbolicAngle::Neg(inner) if inner.as_ref() == b)
                    || matches!(b, SymbolicAngle::Neg(inner) if inner.as_ref() == a)
                {
                    Some(ZxAngle::PiQuarter(0))
                } else {
                    None
                }
            }
            (a, b) => {
                let ra = a.as_rad_opt()?;
                let rb = b.as_rad_opt()?;
                Self::from_rad(ra + rb).ok()
            }
        }
    }

    fn into_angle_value(self) -> AngleValue {
        match self {
            ZxAngle::PiQuarter(k) => AngleValue::Concrete((k as f64) * (PI * 0.25)),
            ZxAngle::Rad(r) => AngleValue::Concrete(r),
            ZxAngle::Sym(s) => AngleValue::Symbolic(s),
        }
    }
}

#[derive(Clone, Debug)]
enum ZxGate {
    H(usize),
    Y(usize),
    Rz(usize, ZxAngle),
    Rx(usize, ZxAngle),
    Ry(usize, ZxAngle),
    Cnot(usize, usize),
    Cz(usize, usize),
    Swap(usize, usize),
}

impl ZxGate {
    fn from_gate_op(op: &GateOp) -> Result<Option<Self>, QasmError> {
        match op {
            GateOp::H(q) => Ok(Some(ZxGate::H(*q))),
            GateOp::X(q) => Ok(Some(ZxGate::Rx(*q, ZxAngle::PiQuarter(4)))),
            GateOp::Y(q) => Ok(Some(ZxGate::Y(*q))),
            GateOp::Z(q) => Ok(Some(ZxGate::Rz(*q, ZxAngle::PiQuarter(4)))),
            GateOp::S(q) => Ok(Some(ZxGate::Rz(*q, ZxAngle::PiQuarter(2)))),
            GateOp::Sdg(q) => Ok(Some(ZxGate::Rz(*q, ZxAngle::PiQuarter(6)))),
            GateOp::T(q) => Ok(Some(ZxGate::Rz(*q, ZxAngle::PiQuarter(1)))),
            GateOp::Tdg(q) => Ok(Some(ZxGate::Rz(*q, ZxAngle::PiQuarter(7)))),
            GateOp::Rx(q, a) => Ok(Some(ZxGate::Rx(*q, ZxAngle::from_value(a)?))),
            GateOp::Ry(q, a) => Ok(Some(ZxGate::Ry(*q, ZxAngle::from_value(a)?))),
            GateOp::Rz(q, a) => Ok(Some(ZxGate::Rz(*q, ZxAngle::from_value(a)?))),
            GateOp::Cnot(c, t) => Ok(Some(ZxGate::Cnot(*c, *t))),
            GateOp::Cz(a, b) => Ok(Some(ZxGate::Cz((*a).min(*b), (*a).max(*b)))),
            GateOp::Swap(a, b) => Ok(Some(ZxGate::Swap((*a).min(*b), (*a).max(*b)))),
            GateOp::Reset(_) | GateOp::Measure { .. } => Ok(None),
        }
    }

    fn into_gate_op(self) -> GateOp {
        match self {
            ZxGate::H(q) => GateOp::H(q),
            ZxGate::Y(q) => GateOp::Y(q),
            ZxGate::Rz(q, ZxAngle::PiQuarter(1)) => GateOp::T(q),
            ZxGate::Rz(q, ZxAngle::PiQuarter(2)) => GateOp::S(q),
            ZxGate::Rz(q, ZxAngle::PiQuarter(4)) => GateOp::Z(q),
            ZxGate::Rz(q, ZxAngle::PiQuarter(6)) => GateOp::Sdg(q),
            ZxGate::Rz(q, ZxAngle::PiQuarter(7)) => GateOp::Tdg(q),
            ZxGate::Rz(q, a) => GateOp::Rz(q, a.into_angle_value()),
            ZxGate::Rx(q, ZxAngle::PiQuarter(4)) => GateOp::X(q),
            ZxGate::Rx(q, a) => GateOp::Rx(q, a.into_angle_value()),
            ZxGate::Ry(q, a) => GateOp::Ry(q, a.into_angle_value()),
            ZxGate::Cnot(c, t) => GateOp::Cnot(c, t),
            ZxGate::Cz(a, b) => GateOp::Cz(a, b),
            ZxGate::Swap(a, b) => GateOp::Swap(a, b),
        }
    }

    fn push_gate_ops(self, preserve_clifford_t: bool, out: &mut Vec<GateOp>) {
        if !preserve_clifford_t {
            out.push(self.into_gate_op());
            return;
        }
        fn push_rz_pi4(q: usize, k: i32, out: &mut Vec<GateOp>) {
            match k.rem_euclid(8) {
                0 => {}
                1 => out.push(GateOp::T(q)),
                2 => out.push(GateOp::S(q)),
                3 => {
                    out.push(GateOp::S(q));
                    out.push(GateOp::T(q));
                }
                4 => out.push(GateOp::Z(q)),
                5 => {
                    out.push(GateOp::Z(q));
                    out.push(GateOp::T(q));
                }
                6 => out.push(GateOp::Sdg(q)),
                7 => out.push(GateOp::Tdg(q)),
                _ => unreachable!(),
            }
        }
        match self {
            ZxGate::H(q) => out.push(GateOp::H(q)),
            ZxGate::Y(q) => out.push(GateOp::Y(q)),
            ZxGate::Rz(q, ZxAngle::PiQuarter(k)) => push_rz_pi4(q, k, out),
            ZxGate::Rz(q, a) => out.push(GateOp::Rz(q, a.into_angle_value())),
            ZxGate::Rx(q, ZxAngle::PiQuarter(k)) => match k.rem_euclid(8) {
                0 => {}
                4 => out.push(GateOp::X(q)),
                km => {
                    out.push(GateOp::H(q));
                    push_rz_pi4(q, km, out);
                    out.push(GateOp::H(q));
                }
            },
            ZxGate::Rx(q, a) => out.push(GateOp::Rx(q, a.into_angle_value())),
            ZxGate::Ry(q, ZxAngle::PiQuarter(k)) => match k.rem_euclid(8) {
                0 => {}
                4 => out.push(GateOp::Y(q)),
                km => {
                    out.push(GateOp::Sdg(q));
                    out.push(GateOp::H(q));
                    push_rz_pi4(q, km, out);
                    out.push(GateOp::H(q));
                    out.push(GateOp::S(q));
                }
            },
            ZxGate::Ry(q, a) => out.push(GateOp::Ry(q, a.into_angle_value())),
            ZxGate::Cnot(c, t) => out.push(GateOp::Cnot(c, t)),
            ZxGate::Cz(a, b) => out.push(GateOp::Cz(a, b)),
            ZxGate::Swap(a, b) => out.push(GateOp::Swap(a, b)),
        }
    }

    fn touches(&self, q: usize) -> bool {
        match self {
            ZxGate::H(a)
            | ZxGate::Y(a)
            | ZxGate::Rz(a, _)
            | ZxGate::Rx(a, _)
            | ZxGate::Ry(a, _) => *a == q,
            ZxGate::Cnot(c, t) | ZxGate::Cz(c, t) | ZxGate::Swap(c, t) => *c == q || *t == q,
        }
    }

    fn qubits(&self) -> (usize, Option<usize>) {
        match self {
            ZxGate::H(a)
            | ZxGate::Y(a)
            | ZxGate::Rz(a, _)
            | ZxGate::Rx(a, _)
            | ZxGate::Ry(a, _) => (*a, None),
            ZxGate::Cnot(c, t) | ZxGate::Cz(c, t) | ZxGate::Swap(c, t) => (*c, Some(*t)),
        }
    }

    fn is_z_diagonal(&self) -> bool {
        matches!(self, ZxGate::Rz(_, _) | ZxGate::Cz(_, _))
    }

    fn commutes_with(&self, other: &ZxGate) -> bool {
        let (a0, a1) = self.qubits();
        let disjoint = !other.touches(a0) && a1.map_or(true, |q| !other.touches(q));
        if disjoint {
            return true;
        }
        if self.is_z_diagonal() && other.is_z_diagonal() {
            return true;
        }
        match (self, other) {
            (ZxGate::Rz(q, _), ZxGate::Cnot(c, _)) | (ZxGate::Cnot(c, _), ZxGate::Rz(q, _)) => {
                q == c
            }
            (ZxGate::Rx(q, _), ZxGate::Cnot(_, t)) | (ZxGate::Cnot(_, t), ZxGate::Rx(q, _)) => {
                q == t
            }
            (ZxGate::Rx(q1, _), ZxGate::Rx(q2, _)) => q1 == q2,
            (ZxGate::Ry(q1, _), ZxGate::Ry(q2, _)) => q1 == q2,
            (ZxGate::Cnot(c1, t1), ZxGate::Cnot(c2, t2)) => c1 != t2 && c2 != t1,
            _ => false,
        }
    }
}

fn find_z_gadget_at(gates: &[ZxGate], start: usize) -> Option<(usize, usize, usize, usize, ZxAngle)> {
    if let ZxGate::Cnot(c, t) = gates[start] {
        let mut r_idx = None;
        for j in (start + 1)..gates.len() {
            if gates[j].touches(c) && !matches!(gates[j], ZxGate::Rz(q, _) if q == c) {
                return None;
            }
            if gates[j].touches(t) {
                if let ZxGate::Rz(qt, ref ang) = gates[j] {
                    if qt == t {
                        r_idx = Some((j, ang.clone()));
                        break;
                    }
                }
                return None;
            }
        }
        let (rj, ang) = r_idx?;
        for k in (rj + 1)..gates.len() {
            if gates[k].touches(c) || gates[k].touches(t) {
                if matches!(gates[k], ZxGate::Cnot(c2, t2) if c2 == c && t2 == t) {
                    return Some((c, t, rj, k, ang));
                }
                if matches!(gates[k], ZxGate::Rz(q, _) if q == c) {
                    continue;
                }
                return None;
            }
        }
    }
    None
}

fn try_zx_gates_to_ct(gates: &[ZxGate]) -> Option<Vec<CtGate>> {
    let mut out = Vec::with_capacity(gates.len() * 2);
    for g in gates {
        match g {
            ZxGate::H(q) => out.push(CtGate::H(*q)),
            ZxGate::Y(q) => {
                out.push(CtGate::Rz(*q, 6));
                out.push(CtGate::H(*q));
                out.push(CtGate::Rz(*q, 4));
                out.push(CtGate::H(*q));
                out.push(CtGate::Rz(*q, 2));
            }
            ZxGate::Rz(q, ZxAngle::PiQuarter(k)) => {
                let km = k.rem_euclid(8) as u8;
                if km != 0 {
                    out.push(CtGate::Rz(*q, km));
                }
            }
            ZxGate::Rx(q, ZxAngle::PiQuarter(k)) => {
                let km = k.rem_euclid(8) as u8;
                if km != 0 {
                    out.push(CtGate::H(*q));
                    out.push(CtGate::Rz(*q, km));
                    out.push(CtGate::H(*q));
                }
            }
            ZxGate::Ry(q, ZxAngle::PiQuarter(k)) => {
                let km = k.rem_euclid(8) as u8;
                if km != 0 {
                    out.push(CtGate::Rz(*q, 6));
                    out.push(CtGate::H(*q));
                    out.push(CtGate::Rz(*q, km));
                    out.push(CtGate::H(*q));
                    out.push(CtGate::Rz(*q, 2));
                }
            }
            ZxGate::Cnot(c, t) => out.push(CtGate::Cnot(*c, *t)),
            ZxGate::Cz(a, b) => {
                out.push(CtGate::H(*b));
                out.push(CtGate::Cnot(*a, *b));
                out.push(CtGate::H(*b));
            }
            ZxGate::Swap(a, b) => {
                out.push(CtGate::Cnot(*a, *b));
                out.push(CtGate::Cnot(*b, *a));
                out.push(CtGate::Cnot(*a, *b));
            }
            _ => return None,
        }
    }
    Some(out)
}

fn ct_to_zx_gates(ops: &[CtGate]) -> Vec<ZxGate> {
    ops.iter()
        .map(|&g| match g {
            CtGate::H(q) => ZxGate::H(q),
            CtGate::Rz(q, k) => ZxGate::Rz(q, ZxAngle::PiQuarter((k & 7) as i32)),
            CtGate::Cnot(c, t) => ZxGate::Cnot(c, t),
        })
        .collect()
}

fn optimize_segment_algebraic(mut g: Vec<ZxGate>, preserve_clifford_t: bool) -> Vec<ZxGate> {
    for _iter in 0..64 {
        let mut changed = false;

        // Pass 1: Remove zero-angle identities
        let before = g.len();
        g.retain(|gate| match gate {
            ZxGate::Rz(_, a) | ZxGate::Rx(_, a) | ZxGate::Ry(_, a) => !a.is_zero(),
            _ => true,
        });
        if g.len() != before {
            changed = true;
        }

        // Pass 2: Commutation-aware pairwise fusion & self-inverse cancellation (tombstone O(1) delete)
        let mut slots: Vec<Option<ZxGate>> = g.into_iter().map(Some).collect();
        let len = slots.len();
        let mut i = 0usize;
        while i < len {
            if slots[i].is_none() {
                i += 1;
                continue;
            }
            let mut merged = false;
            let mut j = i + 1;
            while j < len {
                let Some(ref gj) = slots[j] else {
                    j += 1;
                    continue;
                };
                let gi = slots[i].as_ref().unwrap();
                let action: Option<Option<ZxGate>> = match (gi, gj) {
                    (ZxGate::Rz(q1, a1), ZxGate::Rz(q2, a2)) if q1 == q2 => {
                        a1.try_add(a2).map(|sum| {
                            if sum.is_zero() {
                                None
                            } else {
                                Some(ZxGate::Rz(*q1, sum))
                            }
                        })
                    }
                    (ZxGate::Rx(q1, a1), ZxGate::Rx(q2, a2)) if q1 == q2 => {
                        a1.try_add(a2).map(|sum| {
                            if sum.is_zero() {
                                None
                            } else {
                                Some(ZxGate::Rx(*q1, sum))
                            }
                        })
                    }
                    (ZxGate::Ry(q1, a1), ZxGate::Ry(q2, a2)) if q1 == q2 => {
                        a1.try_add(a2).map(|sum| {
                            if sum.is_zero() {
                                None
                            } else {
                                Some(ZxGate::Ry(*q1, sum))
                            }
                        })
                    }
                    (ZxGate::H(q1), ZxGate::H(q2)) if q1 == q2 => Some(None),
                    (ZxGate::Y(q1), ZxGate::Y(q2)) if q1 == q2 => Some(None),
                    (ZxGate::Cnot(c1, t1), ZxGate::Cnot(c2, t2)) if c1 == c2 && t1 == t2 => {
                        Some(None)
                    }
                    (ZxGate::Cz(a1, b1), ZxGate::Cz(a2, b2))
                        if (a1 == a2 && b1 == b2) || (a1 == b2 && b1 == a2) =>
                    {
                        Some(None)
                    }
                    (ZxGate::Swap(a1, b1), ZxGate::Swap(a2, b2))
                        if (a1 == a2 && b1 == b2) || (a1 == b2 && b1 == a2) =>
                    {
                        Some(None)
                    }
                    _ => None,
                };
                if let Some(replacement) = action {
                    slots[j] = None;
                    slots[i] = replacement;
                    changed = true;
                    merged = true;
                    break;
                }
                if !gi.commutes_with(gj) {
                    break;
                }
                j += 1;
            }
            if !merged || slots[i].is_none() {
                i += 1;
            }
        }
        g = slots.into_iter().flatten().collect();

        // Pass 2b: Pre-Synthesis Z-Phase-Gadget & Control-Rz Diagonal Merge
        // A Z-phase gadget `CNOT(c, t) Rz(t, a) CNOT(c, t) = exp(-i a/2 Z_c Z_t)` is Z-diagonal,
        // so `Rz(q, alpha)` commutes across it even when `q == t` (merges all QFT/QAOA diagonal Rz!).
        let mut i = 0usize;
        while i < g.len() {
            let mut merged = false;
            if let ZxGate::Rz(q, a1) = g[i].clone() {
                let mut j = i + 1;
                while j < g.len() {
                    if let ZxGate::Rz(q2, a2) = &g[j] {
                        if *q2 == q {
                            if let Some(sum) = a1.try_add(a2) {
                                g.remove(j);
                                if sum.is_zero() {
                                    g.remove(i);
                                } else {
                                    g[i] = ZxGate::Rz(q, sum);
                                }
                                changed = true;
                                merged = true;
                                break;
                            } else {
                                break;
                            }
                        }
                    }
                    if g[i].commutes_with(&g[j]) {
                        j += 1;
                        continue;
                    }
                    if let Some((_c, _t, _rj, end, _ang)) = find_z_gadget_at(&g, j) {
                        let inner_ok = g[(j + 1)..end]
                            .iter()
                            .all(|gm| g[i].commutes_with(gm));
                        if inner_ok {
                            j = end + 1;
                            continue;
                        }
                    }
                    break;
                }
            }
            if !merged {
                i += 1;
            }
        }

        // Pass 3: ZX Color-Change rules (H Rz H -> Rx, H Rx H -> Rz, H(t) CNOT(c,t) H(t) -> CZ(c,t))
        // In Clifford+T-preserving mode, skip `H; Rz(a); H -> Rx(a)` for non-Pauli angles so `--clifford-t`
        // NEVER emits illegal `rx(...)` gates (while keeping pure Clifford `H Z H -> X`, `H X H -> Z`, `H CNOT H -> CZ`).
        let n = g.len();
        let mut dead = vec![false; n];
        let mut pass3_changed = false;
        for i in 0..n {
            if dead[i] {
                continue;
            }
            if let ZxGate::H(q) = g[i] {
                let mut mid_opt = None;
                for j in (i + 1)..n {
                    if !dead[j] && g[j].touches(q) {
                        mid_opt = Some(j);
                        break;
                    }
                }
                if let Some(mid) = mid_opt {
                    let mut end_opt = None;
                    for k in (mid + 1)..n {
                        if !dead[k] && g[k].touches(q) {
                            end_opt = Some(k);
                            break;
                        }
                    }
                    if let Some(end) = end_opt {
                        if matches!(g[end], ZxGate::H(qe) if qe == q) {
                            let replacement = match &g[mid] {
                                ZxGate::Rz(qm, ZxAngle::PiQuarter(4)) if *qm == q => {
                                    Some(ZxGate::Rx(q, ZxAngle::PiQuarter(4)))
                                }
                                ZxGate::Rz(qm, a) if !preserve_clifford_t && *qm == q => {
                                    Some(ZxGate::Rx(q, a.clone()))
                                }
                                ZxGate::Rx(qm, a) if *qm == q => Some(ZxGate::Rz(q, a.clone())),
                                ZxGate::Cnot(c, t) if *t == q => {
                                    let (u, v) = if c < t { (*c, *t) } else { (*t, *c) };
                                    Some(ZxGate::Cz(u, v))
                                }
                                _ => None,
                            };
                            if let Some(rep) = replacement {
                                g[mid] = rep;
                                dead[i] = true;
                                dead[end] = true;
                                pass3_changed = true;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        if pass3_changed {
            let mut write = 0usize;
            for read in 0..n {
                if !dead[read] {
                    if write != read {
                        g.swap(write, read);
                    }
                    write += 1;
                }
            }
            g.truncate(write);
        }

        // Pass 4: ZX Phase-Gadget Fusion
        let mut pg_fused = false;
        'pg_outer: for i in 0..g.len() {
            if let Some((c1, t1, r1, end1, a1)) = find_z_gadget_at(&g, i) {
                let pair1 = if c1 < t1 { (c1, t1) } else { (t1, c1) };
                let mut scan = end1 + 1;
                while scan < g.len() {
                    if let Some((c2, t2, r2, end2, a2)) = find_z_gadget_at(&g, scan) {
                        let pair2 = if c2 < t2 { (c2, t2) } else { (t2, c2) };
                        if pair1 == pair2 {
                            if let Some(sum) = a1.try_add(&a2) {
                                g.remove(end2);
                                g.remove(r2);
                                g.remove(scan);
                                if sum.is_zero() {
                                    g.remove(end1);
                                    g.remove(r1);
                                    g.remove(i);
                                } else {
                                    g[r1] = ZxGate::Rz(t1, sum);
                                }
                                changed = true;
                                pg_fused = true;
                                break 'pg_outer;
                            } else {
                                break;
                            }
                        } else {
                            let mut inner_ok = true;
                            for gm in &g[(scan + 1)..end2] {
                                if gm.touches(c1) || gm.touches(t1) {
                                    if !gm.is_z_diagonal() {
                                        inner_ok = false;
                                        break;
                                    }
                                }
                            }
                            if !inner_ok {
                                break;
                            }
                            // Also note r2 is Z-diagonal so inner_ok already permits it
                            let _ = r2;
                            scan = end2 + 1;
                            continue;
                        }
                    }
                    let gs = &g[scan];
                    if (!gs.touches(c1) && !gs.touches(t1)) || gs.is_z_diagonal() {
                        scan += 1;
                        continue;
                    }
                    break;
                }
            }
        }
        if pg_fused {
            continue;
        }

        // Pass 5: CNOT Triangle / Bridge Reduction:
        // Cnot(a,b), Cnot(b,c), Cnot(a,b) -> Cnot(b,c), Cnot(a,c)
        let mut tri_done = false;
        for i in 0..g.len() {
            if let ZxGate::Cnot(a, b) = g[i] {
                let mut mid_opt = None;
                for j in (i + 1)..g.len() {
                    if g[j].touches(a) || g[j].touches(b) {
                        if let ZxGate::Cnot(b2, c) = g[j] {
                            if b2 == b && c != a {
                                mid_opt = Some((j, c));
                            }
                        }
                        break;
                    }
                }
                if let Some((j, c)) = mid_opt {
                    for k in (j + 1)..g.len() {
                        if g[k].touches(a) || g[k].touches(b) || g[k].touches(c) {
                            if matches!(g[k], ZxGate::Cnot(a2, b2) if a2 == a && b2 == b) {
                                g[k] = ZxGate::Cnot(a, c);
                                g.remove(i);
                                changed = true;
                                tri_done = true;
                            }
                            break;
                        }
                    }
                }
            }
            if tri_done {
                break;
            }
        }

        if !changed {
            break;
        }
    }
    g
}

fn optimize_segment(num_qubits: usize, seg: Vec<ZxGate>, preserve_clifford_t: bool) -> Vec<ZxGate> {
    let alg = optimize_segment_algebraic(seg, preserve_clifford_t);
    if num_qubits > 0 && !alg.is_empty() {
        if let Some(ct_in) = try_zx_gates_to_ct(&alg) {
            let t_before = ct_t_count(&ct_in);
            if t_before >= 2 {
                let ct_out = zx_graph_optimize_clifford_t(num_qubits, &ct_in);
                let t_after = ct_t_count(&ct_out);
                if t_after < t_before {
                    return optimize_segment_algebraic(ct_to_zx_gates(&ct_out), preserve_clifford_t);
                }
            }
        }
    }
    alg
}

fn try_optimize_circuit_with_mode(
    circuit: &QuantumCircuit,
    preserve_clifford_t: bool,
) -> Result<QuantumCircuit, QasmError> {
    let mut out_ops = Vec::with_capacity(circuit.ops.len());
    let mut seg: Vec<ZxGate> = Vec::new();

    for op in &circuit.ops {
        if let Some(zg) = ZxGate::from_gate_op(op)? {
            seg.push(zg);
        } else {
            if !seg.is_empty() {
                for opt_g in optimize_segment(
                    circuit.num_qubits,
                    std::mem::take(&mut seg),
                    preserve_clifford_t,
                ) {
                    opt_g.push_gate_ops(preserve_clifford_t, &mut out_ops);
                }
            }
            out_ops.push(op.clone());
        }
    }
    if !seg.is_empty() {
        for opt_g in optimize_segment(circuit.num_qubits, seg, preserve_clifford_t) {
            opt_g.push_gate_ops(preserve_clifford_t, &mut out_ops);
        }
    }

    Ok(QuantumCircuit {
        name: circuit.name.clone(),
        num_qubits: circuit.num_qubits,
        num_cbits: circuit.num_cbits,
        params: circuit.params.clone(),
        ops: out_ops,
        measure_all: circuit.measure_all,
    })
}

/// Applies ZX-calculus (Graph-State Local Complementation + Pivoting + Phase Teleportation
/// + Pre-Synthesis Z-Phase-Gadget Diagonal Merge + algebraic peephole) to `circuit`,
/// rejecting non-finite (`NaN`/`Inf`) gate angles with `QasmError::NonFiniteAngle`.
pub fn try_optimize_circuit(circuit: &QuantumCircuit) -> Result<QuantumCircuit, QasmError> {
    try_optimize_circuit_with_mode(circuit, false)
}

/// Applies ZX-calculus optimization strictly preserving the discrete Clifford+T gate set
/// (skipping Pass 3 `H; Rz; H -> Rx` color-change and expanding `k*pi/4` Z rotations to `{T,S,Z,Sdg,Tdg}`).
pub fn try_optimize_circuit_clifford_t(
    circuit: &QuantumCircuit,
) -> Result<QuantumCircuit, QasmError> {
    try_optimize_circuit_with_mode(circuit, true)
}

/// Applies ZX-calculus / algebraic gate-identity peephole optimization to `circuit`,
/// preserving exact unitary semantics while treating measurements and resets as barriers.
/// If any gate carries a non-finite angle, returns the circuit unoptimized so validators
/// reject it cleanly without turning `Inf` into `NaN`.
pub fn optimize_circuit(circuit: &QuantumCircuit) -> QuantumCircuit {
    try_optimize_circuit(circuit).unwrap_or_else(|_| circuit.clone())
}

/// Applies ZX-calculus optimization strictly preserving the discrete Clifford+T gate set.
pub fn optimize_circuit_clifford_t(circuit: &QuantumCircuit) -> QuantumCircuit {
    try_optimize_circuit_clifford_t(circuit).unwrap_or_else(|_| circuit.clone())
}

/// Exact dense statevector simulator for differential unitary verification on small circuits (`N <= 16`).
pub fn simulate_dense(circuit: &QuantumCircuit, init_state: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let dim = 1usize << circuit.num_qubits;
    assert_eq!(init_state.len(), dim, "initial state length mismatch");
    let mut st = init_state.to_vec();
    let cmul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    let cadd = |a: (f64, f64), b: (f64, f64)| (a.0 + b.0, a.1 + b.1);

    let apply_1q = |st: &mut [(f64, f64)], q: usize, u: [[(f64, f64); 2]; 2]| {
        let step = 1usize << q;
        let stride = step << 1;
        let mut base = 0;
        while base < st.len() {
            for off in 0..step {
                let a0 = st[base + off];
                let a1 = st[base + off + step];
                st[base + off] = cadd(cmul(u[0][0], a0), cmul(u[0][1], a1));
                st[base + off + step] = cadd(cmul(u[1][0], a0), cmul(u[1][1], a1));
            }
            base += stride;
        }
    };

    let s2 = std::f64::consts::FRAC_1_SQRT_2;
    let empty_env = std::collections::HashMap::new();
    for op in &circuit.ops {
        match op {
            GateOp::H(q) => apply_1q(&mut st, *q, [[(s2, 0.0), (s2, 0.0)], [(s2, 0.0), (-s2, 0.0)]]),
            GateOp::X(q) => apply_1q(&mut st, *q, [[(0.0, 0.0), (1.0, 0.0)], [(1.0, 0.0), (0.0, 0.0)]]),
            GateOp::Y(q) => apply_1q(&mut st, *q, [[(0.0, 0.0), (0.0, -1.0)], [(0.0, 1.0), (0.0, 0.0)]]),
            GateOp::Z(q) => apply_1q(&mut st, *q, [[(1.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (-1.0, 0.0)]]),
            GateOp::S(q) => apply_1q(&mut st, *q, [[(1.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (0.0, 1.0)]]),
            GateOp::Sdg(q) => apply_1q(&mut st, *q, [[(1.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (0.0, -1.0)]]),
            GateOp::T(q) => {
                let (s, c) = (PI * 0.25).sin_cos();
                apply_1q(&mut st, *q, [[(1.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (c, s)]]);
            }
            GateOp::Tdg(q) => {
                let (s, c) = (PI * 0.25).sin_cos();
                apply_1q(&mut st, *q, [[(1.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (c, -s)]]);
            }
            GateOp::Rx(q, ang) => {
                let theta = match ang {
                    AngleValue::Concrete(v) => *v,
                    AngleValue::Symbolic(s) => s.try_eval(&empty_env).expect("symbolic angle in simulate_dense"),
                };
                let (s, c) = (0.5 * theta).sin_cos();
                apply_1q(&mut st, *q, [[(c, 0.0), (0.0, -s)], [(0.0, -s), (c, 0.0)]]);
            }
            GateOp::Ry(q, ang) => {
                let theta = match ang {
                    AngleValue::Concrete(v) => *v,
                    AngleValue::Symbolic(s) => s.try_eval(&empty_env).expect("symbolic angle in simulate_dense"),
                };
                let (s, c) = (0.5 * theta).sin_cos();
                apply_1q(&mut st, *q, [[(c, 0.0), (-s, 0.0)], [(s, 0.0), (c, 0.0)]]);
            }
            GateOp::Rz(q, ang) => {
                let theta = match ang {
                    AngleValue::Concrete(v) => *v,
                    AngleValue::Symbolic(s) => s.try_eval(&empty_env).expect("symbolic angle in simulate_dense"),
                };
                let (s, c) = (0.5 * theta).sin_cos();
                apply_1q(&mut st, *q, [[(c, -s), (0.0, 0.0)], [(0.0, 0.0), (c, s)]]);
            }
            GateOp::Cnot(c, t) => {
                let cm = 1usize << *c;
                let tm = 1usize << *t;
                for i in 0..dim {
                    if (i & cm) != 0 && (i & tm) == 0 {
                        st.swap(i, i | tm);
                    }
                }
            }
            GateOp::Cz(a, b) => {
                let m = (1usize << *a) | (1usize << *b);
                for i in 0..dim {
                    if (i & m) == m {
                        st[i] = (-st[i].0, -st[i].1);
                    }
                }
            }
            GateOp::Swap(a, b) => {
                let ma = 1usize << *a;
                let mb = 1usize << *b;
                for i in 0..dim {
                    if (i & ma) == 0 && (i & mb) != 0 {
                        let j = (i | ma) & !mb;
                        st.swap(i, j);
                    }
                }
            }
            GateOp::Reset(_) | GateOp::Measure { .. } => {}
        }
    }
    st
}

pub fn state_distance_up_to_global_phase(a: &[(f64, f64)], b: &[(f64, f64)]) -> f64 {
    let mut ov = (0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        ov.0 += y.0 * x.0 + y.1 * x.1;
        ov.1 += y.0 * x.1 - y.1 * x.0;
    }
    let norm = (ov.0 * ov.0 + ov.1 * ov.1).sqrt();
    if norm < 1e-15 {
        return 1.0;
    }
    let phase = (ov.0 / norm, ov.1 / norm);
    let mut max_err = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let ry = (phase.0 * y.0 - phase.1 * y.1, phase.0 * y.1 + phase.1 * y.0);
        let d = ((x.0 - ry.0).powi(2) + (x.1 - ry.1).powi(2)).sqrt();
        if d > max_err {
            max_err = d;
        }
    }
    max_err
}
