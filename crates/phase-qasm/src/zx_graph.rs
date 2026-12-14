//! Active-Worklist Graph-State ZX-Calculus Optimizer:
//! Local Complementation + Pivoting + Pivot-Gadget + Pivot-Boundary + Gadget Fusion + Phase Teleportation
//! with `zero_scalar` degree-0 `pi`-spider soundness guard.

use std::collections::{HashMap, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CtGate {
    H(usize),
    Rz(usize, u8), // k * pi/4 mod 2*pi
    Cnot(usize, usize),
}

pub fn ct_t_count(ops: &[CtGate]) -> usize {
    ops.iter()
        .filter(|g| matches!(g, CtGate::Rz(_, k) if (k & 1) == 1))
        .count()
}

pub fn peephole_commuting_ct(n: usize, circ: &[CtGate]) -> Vec<CtGate> {
    if n == 0 {
        return Vec::new();
    }
    let mut cur = circ.to_vec();
    loop {
        let mut out: Vec<Option<CtGate>> = Vec::with_capacity(cur.len());
        let mut last_on_q: Vec<Option<usize>> = vec![None; n];
        let mut changed = false;
        for &g in &cur {
            if let CtGate::Rz(_, k) = g {
                if (k & 7) == 0 {
                    changed = true;
                    continue;
                }
            }
            match g {
                CtGate::H(q) => {
                    if let Some(pi) = last_on_q[q] {
                        if let Some(CtGate::H(pq)) = out[pi] {
                            if pq == q {
                                out[pi] = None;
                                last_on_q[q] = (0..pi).rev().find(|&j| match out[j] {
                                    Some(CtGate::H(x)) | Some(CtGate::Rz(x, _)) => x == q,
                                    Some(CtGate::Cnot(c, t)) => c == q || t == q,
                                    None => false,
                                });
                                changed = true;
                                continue;
                            }
                        }
                    }
                    let idx = out.len();
                    out.push(Some(g));
                    last_on_q[q] = Some(idx);
                }
                CtGate::Rz(q, k) => {
                    let mut merged = false;
                    let mut scan = last_on_q[q];
                    while let Some(pi) = scan {
                        match out[pi] {
                            Some(CtGate::Rz(pq, pk)) if pq == q => {
                                let s = (pk + k) & 7;
                                if s == 0 {
                                    out[pi] = None;
                                    if last_on_q[q] == Some(pi) {
                                        last_on_q[q] = (0..pi).rev().find(|&j| match out[j] {
                                            Some(CtGate::H(x)) | Some(CtGate::Rz(x, _)) => x == q,
                                            Some(CtGate::Cnot(c, t)) => c == q || t == q,
                                            None => false,
                                        });
                                    }
                                } else {
                                    out[pi] = Some(CtGate::Rz(q, s));
                                }
                                changed = true;
                                merged = true;
                                break;
                            }
                            Some(CtGate::Cnot(c, _)) if c == q => {
                                scan = (0..pi).rev().find(|&j| match out[j] {
                                    Some(CtGate::H(x)) | Some(CtGate::Rz(x, _)) => x == q,
                                    Some(CtGate::Cnot(cc, tt)) => cc == q || tt == q,
                                    None => false,
                                });
                            }
                            _ => break,
                        }
                    }
                    if !merged {
                        let idx = out.len();
                        out.push(Some(g));
                        last_on_q[q] = Some(idx);
                    }
                }
                CtGate::Cnot(c, t) => {
                    if let (Some(pic), Some(pit)) = (last_on_q[c], last_on_q[t]) {
                        if pic == pit {
                            if let Some(CtGate::Cnot(pc, pt)) = out[pic] {
                                if pc == c && pt == t {
                                    out[pic] = None;
                                    for &qq in &[c, t] {
                                        last_on_q[qq] = (0..pic).rev().find(|&j| match out[j] {
                                            Some(CtGate::H(x)) | Some(CtGate::Rz(x, _)) => x == qq,
                                            Some(CtGate::Cnot(cc, tt)) => cc == qq || tt == qq,
                                            None => false,
                                        });
                                    }
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                    let idx = out.len();
                    out.push(Some(g));
                    last_on_q[c] = Some(idx);
                    last_on_q[t] = Some(idx);
                }
            }
        }
        cur = out.into_iter().flatten().collect();
        if !changed {
            break;
        }
    }
    cur
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum VKind {
    Input,
    Output,
    Z,
}

#[inline]
fn sorted_xor_inplace(a: &mut Vec<usize>, b: &[usize], skip_self: usize, scratch: &mut Vec<usize>) {
    scratch.clear();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let x = a[i];
        let y = b[j];
        if y == skip_self {
            j += 1;
            continue;
        }
        if x < y {
            scratch.push(x);
            i += 1;
        } else if y < x {
            scratch.push(y);
            j += 1;
        } else {
            i += 1;
            j += 1;
        }
    }
    while i < a.len() {
        scratch.push(a[i]);
        i += 1;
    }
    while j < b.len() {
        let y = b[j];
        if y != skip_self {
            scratch.push(y);
        }
        j += 1;
    }
    std::mem::swap(a, scratch);
}

#[inline]
fn sorted_insert(v: &mut Vec<usize>, x: usize) -> bool {
    match v.binary_search(&x) {
        Ok(_) => false,
        Err(pos) => {
            v.insert(pos, x);
            true
        }
    }
}

#[inline]
fn sorted_remove(v: &mut Vec<usize>, x: usize) -> bool {
    match v.binary_search(&x) {
        Ok(pos) => {
            v.remove(pos);
            true
        }
        Err(_) => false,
    }
}

#[inline]
fn sorted_toggle(v: &mut Vec<usize>, x: usize) {
    match v.binary_search(&x) {
        Ok(pos) => {
            v.remove(pos);
        }
        Err(pos) => {
            v.insert(pos, x);
        }
    }
}

#[derive(Clone, Debug)]
struct FastSpider {
    alive: bool,
    kind: VKind,
    phase: u8,
    origin_gate: Option<(usize, i8)>,
    is_bnd_spider: bool,
    bnd_pin: Option<usize>,
    pin_had: bool,
    had_adj: Vec<usize>,
}

pub struct FastZxGraph {
    verts: Vec<FastSpider>,
    teleports: Vec<(usize, usize, i8)>,
    pub zero_scalar: bool,
    lc_q: VecDeque<usize>,
    piv_q: VecDeque<usize>,
    gad_q: VecDeque<usize>,
    pg_q: VecDeque<usize>,
    pb_q: VecDeque<usize>,
    in_lc: Vec<bool>,
    in_piv: Vec<bool>,
    in_gad: Vec<bool>,
    in_pg: Vec<bool>,
    in_pb: Vec<bool>,
    scr: Vec<usize>,
}

impl FastZxGraph {
    fn new(n_qubits: usize) -> Self {
        Self {
            verts: Vec::with_capacity(n_qubits * 8),
            teleports: Vec::new(),
            zero_scalar: false,
            lc_q: VecDeque::new(),
            piv_q: VecDeque::new(),
            gad_q: VecDeque::new(),
            pg_q: VecDeque::new(),
            pb_q: VecDeque::new(),
            in_lc: Vec::new(),
            in_piv: Vec::new(),
            in_gad: Vec::new(),
            in_pg: Vec::new(),
            in_pb: Vec::new(),
            scr: Vec::with_capacity(64),
        }
    }

    fn alloc_vertex(&mut self, kind: VKind, phase: u8, origin_gate: Option<(usize, i8)>) -> usize {
        let id = self.verts.len();
        self.verts.push(FastSpider {
            alive: true,
            kind,
            phase: phase & 7,
            origin_gate,
            is_bnd_spider: !matches!(kind, VKind::Z),
            bnd_pin: None,
            pin_had: false,
            had_adj: Vec::new(),
        });
        self.in_lc.push(false);
        self.in_piv.push(false);
        self.in_gad.push(false);
        self.in_pg.push(false);
        self.in_pb.push(false);
        id
    }

    #[inline(always)]
    fn is_interior(&self, v: usize) -> bool {
        let s = &self.verts[v];
        s.alive && !s.is_bnd_spider
    }

    #[inline(always)]
    fn is_axel(&self, u: usize) -> bool {
        self.verts[u].had_adj.iter().any(|&nb| {
            let s = &self.verts[nb];
            s.alive && !s.is_bnd_spider && s.had_adj.len() == 1
        })
    }

    #[inline(always)]
    fn mark_dirty(&mut self, u: usize) {
        if !self.is_interior(u) {
            return;
        }
        let ph = self.verts[u].phase;
        let deg = self.verts[u].had_adj.len();
        if deg == 0 {
            if ph == 4 {
                self.zero_scalar = true;
            }
            return;
        }
        if (ph == 2 || ph == 6) && !self.in_lc[u] {
            self.in_lc[u] = true;
            self.lc_q.push_back(u);
        }
        if (ph == 0 || ph == 4) && !self.in_piv[u] {
            self.in_piv[u] = true;
            self.piv_q.push_back(u);
        }
        if deg == 1 && !self.in_gad[u] {
            self.in_gad[u] = true;
            self.gad_q.push_back(u);
        }
        if (ph == 0 || ph == 4) && !self.in_pg[u] {
            self.in_pg[u] = true;
            self.pg_q.push_back(u);
        }
        if (ph == 0 || ph == 4) && !self.in_pb[u] {
            self.in_pb[u] = true;
            self.pb_q.push_back(u);
        }
    }

    fn record_phase_merge(&mut self, dst: usize, src: usize) {
        let o_dst = self.verts[dst].origin_gate;
        let o_src = self.verts[src].origin_gate;
        match (o_dst, o_src) {
            (Some((gd, sd)), Some((gs, ss))) if gd != gs => {
                self.teleports.push((gd, gs, sd * ss));
                if (self.verts[dst].phase & 1) == 0 {
                    self.verts[dst].origin_gate = None;
                }
            }
            (None, Some((gs, ss))) => {
                if (self.verts[dst].phase & 1) == 1 {
                    self.verts[dst].origin_gate = Some((gs, ss));
                }
            }
            (Some(_), None) => {
                if (self.verts[dst].phase & 1) == 0 {
                    self.verts[dst].origin_gate = None;
                }
            }
            _ => {}
        }
    }

    pub fn from_circuit(n_qubits: usize, circ: &[CtGate]) -> Self {
        let mut g = Self::new(n_qubits);
        let mut front: Vec<usize> = Vec::with_capacity(n_qubits);
        let mut front_had: Vec<bool> = vec![false; n_qubits];

        for _ in 0..n_qubits {
            let inp = g.alloc_vertex(VKind::Input, 0, None);
            let sp = g.alloc_vertex(VKind::Z, 0, None);
            g.verts[sp].is_bnd_spider = true;
            g.verts[sp].bnd_pin = Some(inp);
            g.verts[inp].bnd_pin = Some(sp);
            front.push(sp);
        }

        #[inline]
        fn toggle_h(g: &mut FastZxGraph, u: usize, v: usize) {
            if u == v {
                g.verts[u].phase = (g.verts[u].phase + 4) & 7;
                return;
            }
            sorted_toggle(&mut g.verts[u].had_adj, v);
            sorted_toggle(&mut g.verts[v].had_adj, u);
        }

        for (gidx, &gate) in circ.iter().enumerate() {
            match gate {
                CtGate::H(q) => front_had[q] = !front_had[q],
                CtGate::Rz(q, k) => {
                    let k = k & 7;
                    if k == 0 {
                        continue;
                    }
                    let orig = if (k & 1) == 1 { Some((gidx, 1i8)) } else { None };
                    if !front_had[q] {
                        let u = front[q];
                        let tmp = g.alloc_vertex(VKind::Z, k, orig);
                        g.verts[u].phase = (g.verts[u].phase + k) & 7;
                        g.record_phase_merge(u, tmp);
                        g.verts[tmp].alive = false;
                    } else {
                        let v = g.alloc_vertex(VKind::Z, k, orig);
                        toggle_h(&mut g, front[q], v);
                        front[q] = v;
                        front_had[q] = false;
                    }
                }
                CtGate::Cnot(c, t) => {
                    let vc = if front_had[c] {
                        let v = g.alloc_vertex(VKind::Z, 0, None);
                        toggle_h(&mut g, front[c], v);
                        front[c] = v;
                        front_had[c] = false;
                        v
                    } else {
                        front[c]
                    };
                    let vt = if front_had[t] {
                        front[t]
                    } else {
                        let v = g.alloc_vertex(VKind::Z, 0, None);
                        toggle_h(&mut g, front[t], v);
                        front[t] = v;
                        v
                    };
                    toggle_h(&mut g, vc, vt);
                    front_had[t] = true;
                }
            }
        }

        for q in 0..n_qubits {
            let out_b = g.alloc_vertex(VKind::Output, 0, None);
            let out_sp = g.alloc_vertex(VKind::Z, 0, None);
            g.verts[out_sp].is_bnd_spider = true;
            g.verts[out_sp].bnd_pin = Some(out_b);
            g.verts[out_b].bnd_pin = Some(out_sp);

            if front_had[q] {
                toggle_h(&mut g, front[q], out_sp);
            } else {
                let u = front[q];
                if !g.verts[u].is_bnd_spider {
                    g.verts[out_sp].phase = g.verts[u].phase;
                    g.verts[out_sp].origin_gate = g.verts[u].origin_gate;
                    let nbs = std::mem::take(&mut g.verts[u].had_adj);
                    g.verts[u].alive = false;
                    for nb in nbs {
                        sorted_remove(&mut g.verts[nb].had_adj, u);
                        toggle_h(&mut g, out_sp, nb);
                    }
                } else {
                    let mid = g.alloc_vertex(VKind::Z, 0, None);
                    toggle_h(&mut g, u, mid);
                    toggle_h(&mut g, mid, out_sp);
                }
            }
        }

        for v in 0..g.verts.len() {
            g.mark_dirty(v);
        }
        g
    }

    fn remove_vertex(&mut self, v: usize) {
        if !self.verts[v].alive {
            return;
        }
        let nbs = std::mem::take(&mut self.verts[v].had_adj);
        for nb in nbs {
            sorted_remove(&mut self.verts[nb].had_adj, v);
        }
        self.verts[v].alive = false;
    }

    fn apply_lcomp(&mut self, u: usize) {
        let ph = self.verts[u].phase;
        let delta: u8 = if ph == 2 { 6 } else { 2 };
        let nbs = std::mem::take(&mut self.verts[u].had_adj);
        self.verts[u].alive = false;
        let mut scr = std::mem::take(&mut self.scr);
        for &x in &nbs {
            sorted_remove(&mut self.verts[x].had_adj, u);
            self.verts[x].phase = (self.verts[x].phase + delta) & 7;
            sorted_xor_inplace(&mut self.verts[x].had_adj, &nbs, x, &mut scr);
        }
        self.scr = scr;
        for &x in &nbs {
            self.mark_dirty(x);
        }
    }

    fn apply_pivot(&mut self, u: usize, v: usize) {
        let pu = self.verts[u].phase;
        let pv = self.verts[v].phase;
        let nu = std::mem::take(&mut self.verts[u].had_adj);
        let nv = std::mem::take(&mut self.verts[v].had_adj);
        self.verts[u].alive = false;
        self.verts[v].alive = false;

        let mut only_u = Vec::with_capacity(nu.len());
        let mut only_v = Vec::with_capacity(nv.len());
        let mut common = Vec::with_capacity(nu.len().min(nv.len()));
        let (mut i, mut j) = (0usize, 0usize);
        while i < nu.len() && j < nv.len() {
            let a = nu[i];
            let b = nv[j];
            if a == v {
                i += 1;
                continue;
            }
            if b == u {
                j += 1;
                continue;
            }
            if a < b {
                only_u.push(a);
                i += 1;
            } else if b < a {
                only_v.push(b);
                j += 1;
            } else {
                common.push(a);
                i += 1;
                j += 1;
            }
        }
        while i < nu.len() {
            if nu[i] != v {
                only_u.push(nu[i]);
            }
            i += 1;
        }
        while j < nv.len() {
            if nv[j] != u {
                only_v.push(nv[j]);
            }
            j += 1;
        }

        let merge2 = |x: &[usize], y: &[usize]| -> Vec<usize> {
            let mut r = Vec::with_capacity(x.len() + y.len());
            let (mut a, mut b) = (0, 0);
            while a < x.len() && b < y.len() {
                if x[a] < y[b] {
                    r.push(x[a]);
                    a += 1;
                } else {
                    r.push(y[b]);
                    b += 1;
                }
            }
            r.extend_from_slice(&x[a..]);
            r.extend_from_slice(&y[b..]);
            r
        };
        let vc = merge2(&only_v, &common);
        let uc = merge2(&only_u, &common);
        let uv = merge2(&only_u, &only_v);

        let c_delta = (pu + pv + 4) & 7;
        let mut scr = std::mem::take(&mut self.scr);
        for &a in &only_u {
            sorted_remove(&mut self.verts[a].had_adj, u);
            if pv == 4 {
                self.verts[a].phase = (self.verts[a].phase + 4) & 7;
            }
            sorted_xor_inplace(&mut self.verts[a].had_adj, &vc, a, &mut scr);
        }
        for &b in &only_v {
            sorted_remove(&mut self.verts[b].had_adj, v);
            if pu == 4 {
                self.verts[b].phase = (self.verts[b].phase + 4) & 7;
            }
            sorted_xor_inplace(&mut self.verts[b].had_adj, &uc, b, &mut scr);
        }
        for &c in &common {
            sorted_remove(&mut self.verts[c].had_adj, u);
            sorted_remove(&mut self.verts[c].had_adj, v);
            self.verts[c].phase = (self.verts[c].phase + c_delta) & 7;
            sorted_xor_inplace(&mut self.verts[c].had_adj, &uv, c, &mut scr);
        }
        self.scr = scr;
        for &a in &only_u {
            self.mark_dirty(a);
        }
        for &b in &only_v {
            self.mark_dirty(b);
        }
        for &c in &common {
            self.mark_dirty(c);
        }
    }

    fn apply_pivot_gadget(&mut self, u: usize, v: usize) {
        let v_phase = self.verts[v].phase;
        let v_orig = self.verts[v].origin_gate;
        self.verts[v].phase = 0;
        self.verts[v].origin_gate = None;
        let w = self.alloc_vertex(VKind::Z, 0, None);
        let g = self.alloc_vertex(VKind::Z, v_phase, v_orig);
        sorted_insert(&mut self.verts[v].had_adj, w);
        sorted_insert(&mut self.verts[w].had_adj, v);
        sorted_insert(&mut self.verts[w].had_adj, g);
        sorted_insert(&mut self.verts[g].had_adj, w);
        self.apply_pivot(u, v);
        self.mark_dirty(g);
        self.mark_dirty(w);
    }

    fn apply_pivot_boundary(&mut self, u: usize, v: usize) {
        let bnd = match self.verts[v].bnd_pin {
            Some(b) => b,
            None => return,
        };
        let v_phase = self.verts[v].phase;
        let v_orig = self.verts[v].origin_gate;
        let mut new_g = None;
        if v_phase != 0 {
            self.verts[v].phase = 0;
            self.verts[v].origin_gate = None;
            let w = self.alloc_vertex(VKind::Z, 0, None);
            let g = self.alloc_vertex(VKind::Z, v_phase, v_orig);
            sorted_insert(&mut self.verts[v].had_adj, w);
            sorted_insert(&mut self.verts[w].had_adj, v);
            sorted_insert(&mut self.verts[w].had_adj, g);
            sorted_insert(&mut self.verts[g].had_adj, w);
            new_g = Some((g, w));
        }
        self.verts[v].is_bnd_spider = false;
        self.verts[v].bnd_pin = None;
        self.verts[bnd].pin_had = !self.verts[bnd].pin_had;
        let b_sp = self.alloc_vertex(VKind::Z, 0, None);
        self.verts[b_sp].is_bnd_spider = true;
        self.verts[b_sp].bnd_pin = Some(bnd);
        self.verts[bnd].bnd_pin = Some(b_sp);
        sorted_insert(&mut self.verts[b_sp].had_adj, v);
        sorted_insert(&mut self.verts[v].had_adj, b_sp);
        self.apply_pivot(u, v);
        if let Some((g, w)) = new_g {
            self.mark_dirty(g);
            self.mark_dirty(w);
        }
    }

    fn simplify_gadgets_fast(
        &mut self,
        gadget_index: &mut HashMap<Vec<usize>, Vec<(usize, usize)>>,
    ) -> bool {
        let mut changed = false;
        let mut dirty_keys: Vec<Vec<usize>> = Vec::new();
        while let Some(g) = self.gad_q.pop_front() {
            self.in_gad[g] = false;
            if !self.is_interior(g) || self.verts[g].had_adj.len() != 1 {
                continue;
            }
            let w = self.verts[g].had_adj[0];
            if !self.is_interior(w) {
                continue;
            }
            if self.verts[w].phase != 0 && self.verts[w].phase != 4 {
                continue;
            }
            if self.verts[w].phase == 4 {
                self.verts[w].phase = 0;
                self.verts[g].phase = (8 - self.verts[g].phase) & 7;
                if let Some((gid, sgn)) = self.verts[g].origin_gate {
                    self.verts[g].origin_gate = Some((gid, -sgn));
                }
                changed = true;
            }
            if self.verts[g].phase == 0 {
                let wnbs = self.verts[w].had_adj.clone();
                self.remove_vertex(g);
                self.remove_vertex(w);
                for nb in wnbs {
                    if nb != g {
                        self.mark_dirty(nb);
                    }
                }
                changed = true;
                continue;
            }
            if self.verts[g].phase == 4 {
                let wnbs = self.verts[w].had_adj.clone();
                self.remove_vertex(g);
                self.remove_vertex(w);
                for nb in wnbs {
                    if nb != g && self.verts[nb].alive {
                        self.verts[nb].phase = (self.verts[nb].phase + 4) & 7;
                        self.mark_dirty(nb);
                    }
                }
                changed = true;
                continue;
            }
            if self.verts[g].phase == 2 || self.verts[g].phase == 6 {
                if !self.in_lc[g] {
                    self.in_lc[g] = true;
                    self.lc_q.push_back(g);
                }
                changed = true;
                continue;
            }
            let targets: Vec<usize> = self.verts[w]
                .had_adj
                .iter()
                .copied()
                .filter(|&x| x != g)
                .collect();
            if targets.is_empty() {
                self.remove_vertex(g);
                self.remove_vertex(w);
                changed = true;
                continue;
            }
            if targets.len() == 1 {
                let s = targets[0];
                if self.verts[s].alive {
                    self.verts[s].phase = (self.verts[s].phase + self.verts[g].phase) & 7;
                    self.record_phase_merge(s, g);
                    self.remove_vertex(g);
                    self.remove_vertex(w);
                    self.mark_dirty(s);
                    changed = true;
                    continue;
                }
            }
            let entry = gadget_index.entry(targets.clone()).or_default();
            if !entry.iter().any(|&(eg, _)| eg == g) {
                entry.push((g, w));
            }
            if entry.len() >= 2 {
                dirty_keys.push(targets);
            }
        }
        for key in dirty_keys {
            if let Some(list) = gadget_index.get_mut(&key) {
                list.retain(|&(g, w)| {
                    self.is_interior(g)
                        && self.verts[g].had_adj.len() == 1
                        && self.verts[g].had_adj[0] == w
                        && self.is_interior(w)
                        && (self.verts[w].phase == 0 || self.verts[w].phase == 4)
                        && self.verts[w].had_adj.len() == key.len() + 1
                        && self.verts[w]
                            .had_adj
                            .iter()
                            .filter(|&&x| x != g)
                            .eq(key.iter())
                });
                if list.len() < 2 {
                    continue;
                }
                let (g0, w0) = list[0];
                if self.verts[w0].phase == 4 {
                    self.verts[w0].phase = 0;
                    self.verts[g0].phase = (8 - self.verts[g0].phase) & 7;
                    if let Some((gid, sgn)) = self.verts[g0].origin_gate {
                        self.verts[g0].origin_gate = Some((gid, -sgn));
                    }
                }
                let rest: Vec<(usize, usize)> = list[1..].to_vec();
                list.truncate(1);
                for (gi, wi) in rest {
                    if self.verts[wi].phase == 4 {
                        self.verts[wi].phase = 0;
                        self.verts[gi].phase = (8 - self.verts[gi].phase) & 7;
                        if let Some((gid, sgn)) = self.verts[gi].origin_gate {
                            self.verts[gi].origin_gate = Some((gid, -sgn));
                        }
                    }
                    self.verts[g0].phase = (self.verts[g0].phase + self.verts[gi].phase) & 7;
                    self.record_phase_merge(g0, gi);
                    self.remove_vertex(gi);
                    self.remove_vertex(wi);
                    changed = true;
                }
                if self.verts[g0].phase == 0 {
                    let wnbs = self.verts[w0].had_adj.clone();
                    self.remove_vertex(g0);
                    self.remove_vertex(w0);
                    list.clear();
                    for nb in wnbs {
                        if nb != g0 {
                            self.mark_dirty(nb);
                        }
                    }
                } else if self.verts[g0].phase == 4 {
                    let wnbs = self.verts[w0].had_adj.clone();
                    self.remove_vertex(g0);
                    self.remove_vertex(w0);
                    list.clear();
                    for nb in wnbs {
                        if nb != g0 && self.verts[nb].alive {
                            self.verts[nb].phase = (self.verts[nb].phase + 4) & 7;
                            self.mark_dirty(nb);
                        }
                    }
                } else if self.verts[g0].phase == 2 || self.verts[g0].phase == 6 {
                    list.clear();
                    if !self.in_lc[g0] {
                        self.in_lc[g0] = true;
                        self.lc_q.push_back(g0);
                    }
                }
            }
        }
        changed
    }

    pub fn full_reduce(&mut self) {
        let mut gadget_index: HashMap<Vec<usize>, Vec<(usize, usize)>> = HashMap::new();
        loop {
            while let Some(u) = self.lc_q.pop_front() {
                self.in_lc[u] = false;
                if self.is_interior(u) && (self.verts[u].phase == 2 || self.verts[u].phase == 6) {
                    self.apply_lcomp(u);
                }
            }
            while let Some(u) = self.piv_q.pop_front() {
                self.in_piv[u] = false;
                if !self.is_interior(u) || (self.verts[u].phase != 0 && self.verts[u].phase != 4) {
                    continue;
                }
                if self.is_axel(u) {
                    continue;
                }
                let cand = self.verts[u].had_adj.iter().copied().find(|&v| {
                    self.is_interior(v)
                        && (self.verts[v].phase == 0 || self.verts[v].phase == 4)
                        && !self.is_axel(v)
                });
                if let Some(v) = cand {
                    self.apply_pivot(u, v);
                    if !self.lc_q.is_empty() {
                        break;
                    }
                }
            }
            if !self.lc_q.is_empty() {
                continue;
            }
            if self.simplify_gadgets_fast(&mut gadget_index) {
                continue;
            }
            let mut did_pg = false;
            while let Some(u) = self.pg_q.pop_front() {
                self.in_pg[u] = false;
                if !self.is_interior(u) || (self.verts[u].phase != 0 && self.verts[u].phase != 4) {
                    continue;
                }
                if self.is_axel(u) {
                    continue;
                }
                let cand = self.verts[u].had_adj.iter().copied().find(|&v| {
                    self.is_interior(v)
                        && (self.verts[v].phase & 1) == 1
                        && self.verts[v].had_adj.len() > 1
                });
                if let Some(v) = cand {
                    self.apply_pivot_gadget(u, v);
                    did_pg = true;
                    break;
                }
            }
            if did_pg {
                continue;
            }
            let mut did_pb = false;
            while let Some(u) = self.pb_q.pop_front() {
                self.in_pb[u] = false;
                if !self.is_interior(u) || (self.verts[u].phase != 0 && self.verts[u].phase != 4) {
                    continue;
                }
                if self.is_axel(u) {
                    continue;
                }
                let cand = self.verts[u].had_adj.iter().copied().find(|&v| {
                    self.verts[v].alive
                        && self.verts[v].is_bnd_spider
                        && matches!(self.verts[v].kind, VKind::Z)
                });
                if let Some(v) = cand {
                    self.apply_pivot_boundary(u, v);
                    did_pb = true;
                    break;
                }
            }
            if did_pb {
                continue;
            }
            for v in 0..self.verts.len() {
                if self.is_interior(v) && self.verts[v].had_adj.len() == 1 {
                    let w = self.verts[v].had_adj[0];
                    if self.is_interior(w)
                        && (self.verts[w].phase == 0 || self.verts[w].phase == 4)
                        && !self.in_gad[v]
                    {
                        self.in_gad[v] = true;
                        self.gad_q.push_back(v);
                    }
                }
            }
            if !self.gad_q.is_empty() && self.simplify_gadgets_fast(&mut gadget_index) {
                continue;
            }
            break;
        }
        for s in &self.verts {
            if s.alive
                && matches!(s.kind, VKind::Z)
                && !s.is_bnd_spider
                && s.had_adj.is_empty()
                && s.phase == 4
            {
                self.zero_scalar = true;
            }
        }
    }

    pub fn apply_phase_teleportation(&self, n: usize, orig: &[CtGate]) -> Vec<CtGate> {
        let mut phases: Vec<Option<u8>> = orig
            .iter()
            .map(|&g| match g {
                CtGate::Rz(_, k) => Some(k & 7),
                _ => None,
            })
            .collect();
        for &(dst, src, sgn) in &self.teleports {
            if let (Some(pd), Some(ps)) = (phases[dst], phases[src]) {
                let delta = if sgn >= 0 { ps } else { (8 - ps) & 7 };
                phases[dst] = Some((pd + delta) & 7);
                phases[src] = Some(0);
            }
        }
        let mut out = Vec::with_capacity(orig.len());
        for (i, &g) in orig.iter().enumerate() {
            match g {
                CtGate::Rz(q, _) => {
                    let k = phases[i].unwrap() & 7;
                    if k != 0 {
                        out.push(CtGate::Rz(q, k));
                    }
                }
                other => out.push(other),
            }
        }
        peephole_commuting_ct(n, &out)
    }

    pub fn teleport_count(&self) -> usize {
        self.teleports.len()
    }
}

/// Runs Graph-State ZX-Calculus (Local Complementation + Pivoting + Pivot-Gadget + Pivot-Boundary
/// + Gadget Fusion + Phase Teleportation) + commuting peephole on a Clifford+T gate segment.
pub fn zx_graph_optimize_clifford_t(n_qubits: usize, ops: &[CtGate]) -> Vec<CtGate> {
    if n_qubits == 0 || ops.is_empty() {
        return ops.to_vec();
    }
    let mut cur = peephole_commuting_ct(n_qubits, ops);
    for _ in 0..8 {
        let prev_t = ct_t_count(&cur);
        let prev_len = cur.len();
        let mut zx = FastZxGraph::from_circuit(n_qubits, &cur);
        zx.full_reduce();
        if zx.zero_scalar || zx.teleport_count() == 0 {
            break;
        }
        let next = zx.apply_phase_teleportation(n_qubits, &cur);
        let next_t = ct_t_count(&next);
        if next_t < prev_t || (next_t == prev_t && next.len() < prev_len) {
            cur = next;
        } else {
            break;
        }
    }
    cur
}
