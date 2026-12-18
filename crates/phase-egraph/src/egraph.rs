use std::collections::{HashMap, HashSet};

use phase_hir::effect;
use serde::{Deserialize, Serialize};

use crate::ir::{EClassId, ENode, ENodeKey, EffectMask, PhaseOp};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EClass {
    pub id: EClassId,
    pub nodes: Vec<ENode>,
    pub parents: Vec<(EClassId, usize)>,
    /// Cached transitive effect mask across this class and all reachable children.
    #[serde(default)]
    pub effect_mask: EffectMask,
}

#[derive(Debug, Clone)]
pub struct EGraph {
    parent: Vec<u32>,
    classes: Vec<Option<EClass>>,
    memo: HashMap<ENodeKey, EClassId>,
    pending: Vec<EClassId>,
    mem_epoch: u64,
}

impl Default for EGraph {
    fn default() -> Self {
        Self {
            parent: Vec::new(),
            classes: Vec::new(),
            memo: HashMap::new(),
            pending: Vec::new(),
            mem_epoch: 1,
        }
    }
}

#[inline]
fn is_non_cse_node(node: &ENode) -> bool {
    node.effect_mask.is_barrier()
        || node
            .effect_mask
            .has(effect::REGION_ALLOC | effect::TENSOR_AD)
}

#[inline]
fn is_mem_read_node(node: &ENode) -> bool {
    node.effect_mask.has(effect::MEM_READ) || matches!(node.op, PhaseOp::SoaLoad { .. })
}

impl EGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn mem_epoch(&self) -> u64 {
        self.mem_epoch
    }

    pub fn bump_mem_epoch(&mut self) {
        self.mem_epoch = self.mem_epoch.wrapping_add(1).max(1);
    }

    /// Construct an `EGraph` directly from raw e-classes (useful for testing cyclic or
    /// arbitrarily shuffled e-graphs without hashcons deduplication).
    pub fn from_raw_classes(raw_classes: Vec<Vec<ENode>>) -> Self {
        let n = raw_classes.len();
        let mut parent = Vec::with_capacity(n);
        let mut classes = Vec::with_capacity(n);
        for (i, nodes) in raw_classes.into_iter().enumerate() {
            parent.push(i as u32);
            classes.push(Some(EClass {
                id: EClassId(i as u32),
                nodes,
                parents: Vec::new(),
                effect_mask: EffectMask::PURE_MASK,
            }));
        }
        let mut eg = Self {
            parent,
            classes,
            memo: HashMap::new(),
            pending: Vec::new(),
            mem_epoch: 1,
        };
        eg.recompute_all_effect_masks();
        eg
    }

    pub fn num_classes(&self) -> usize {
        self.classes.iter().filter(|c| c.is_some()).count()
    }

    pub fn total_slots(&self) -> usize {
        self.classes.len()
    }

    pub fn total_nodes(&self) -> usize {
        self.classes
            .iter()
            .filter_map(|c| c.as_ref())
            .map(|c| c.nodes.len())
            .sum()
    }

    #[inline]
    pub fn find(&self, mut id: EClassId) -> EClassId {
        while (id.0 as usize) < self.parent.len() {
            let p = self.parent[id.0 as usize];
            if p == id.0 {
                break;
            }
            id = EClassId(p);
        }
        id
    }

    #[inline]
    pub fn find_mut(&mut self, id: EClassId) -> EClassId {
        let root = self.find(id);
        let mut cur = id;
        while cur != root {
            let next = EClassId(self.parent[cur.0 as usize]);
            self.parent[cur.0 as usize] = root.0;
            cur = next;
        }
        root
    }

    pub fn class(&self, id: EClassId) -> Option<&EClass> {
        let cid = self.find(id);
        self.classes.get(cid.as_usize()).and_then(|c| c.as_ref())
    }

    pub fn canonical_classes(&self) -> Vec<(EClassId, &EClass)> {
        self.classes
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| {
                slot.as_ref()
                    .filter(|_| self.parent[idx] == idx as u32)
                    .map(|cls| (EClassId(idx as u32), cls))
            })
            .collect()
    }

    /// Transitive effect mask across `id` and all reachable child e-classes (O(1) cached).
    #[inline]
    pub fn class_effect_mask(&self, id: EClassId) -> EffectMask {
        let root = self.find(id);
        self.classes
            .get(root.as_usize())
            .and_then(|c| c.as_ref())
            .map_or(EffectMask::PURE_MASK, |cls| cls.effect_mask)
    }

    fn recompute_all_effect_masks(&mut self) {
        let n = self.classes.len();
        for i in 0..n {
            if let Some(cls) = &mut self.classes[i] {
                let mut m = 0u16;
                for node in &cls.nodes {
                    m |= node.effect_mask.bits();
                }
                cls.effect_mask = EffectMask::from_raw(m);
            }
        }
        loop {
            let mut changed = false;
            for i in 0..n {
                let Some(cls) = &self.classes[i] else { continue };
                let cur = cls.effect_mask.bits();
                let mut next = cur;
                for node in &cls.nodes {
                    for &ch in &node.children {
                        let rc = self.find(ch).as_usize();
                        if let Some(Some(ccls)) = self.classes.get(rc) {
                            next |= ccls.effect_mask.bits();
                        }
                    }
                }
                if next != cur {
                    if let Some(cls_mut) = &mut self.classes[i] {
                        cls_mut.effect_mask = EffectMask::from_raw(next);
                    }
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn propagate_effect_mask_up(&mut self, start: EClassId, add_bits: u16) {
        if add_bits == 0 {
            return;
        }
        let mut stack = vec![start];
        while let Some(cid) = stack.pop() {
            let root = self.find(cid);
            let Some(Some(cls)) = self.classes.get_mut(root.as_usize()) else {
                continue;
            };
            let prev = cls.effect_mask.bits();
            let next = prev | add_bits;
            if next == prev {
                continue;
            }
            cls.effect_mask = EffectMask::from_raw(next);
            let parents: Vec<EClassId> = cls.parents.iter().map(|&(p, _)| p).collect();
            for p in parents {
                stack.push(p);
            }
        }
    }

    pub fn add(&mut self, mut node: ENode) -> EClassId {
        for ch in &mut node.children {
            *ch = self.find_mut(*ch);
        }
        if node.effect_mask.is_barrier() {
            self.bump_mem_epoch();
        } else if is_mem_read_node(&node) && node.mem_epoch == 0 {
            node.mem_epoch = self.mem_epoch;
        }
        let non_cse = is_non_cse_node(&node);
        let key = node.canonical_key(|c| self.find(c));

        // Never CSE / hashcons barrier, REGION_ALLOC, or TENSOR_AD operations.
        // MEM_READ operations include `mem_epoch` in `key`, so loads across a MEM_WRITE
        // barrier never CSE together.
        if !non_cse {
            if let Some(&existing) = self.memo.get(&key) {
                return self.find_mut(existing);
            }
        }

        let id = EClassId(self.parent.len() as u32);
        self.parent.push(id.0);

        for (child_idx, &ch) in node.children.iter().enumerate() {
            let c_root = self.find_mut(ch);
            if let Some(Some(ch_cls)) = self.classes.get_mut(c_root.as_usize()) {
                ch_cls.parents.push((id, child_idx));
            }
        }

        let mut mask_bits = node.effect_mask.bits();
        for &ch in &node.children {
            let c_root = self.find(ch);
            if let Some(Some(ch_cls)) = self.classes.get(c_root.as_usize()) {
                mask_bits |= ch_cls.effect_mask.bits();
            }
        }
        self.classes.push(Some(EClass {
            id,
            nodes: vec![node],
            parents: Vec::new(),
            effect_mask: EffectMask::from_raw(mask_bits),
        }));
        if !non_cse {
            self.memo.insert(key, id);
        }
        id
    }

    /// Merge two e-classes. Returns `true` if a union occurred.
    /// Soundness guard: refuses to union two distinct classes if either carries an effect barrier.
    pub fn union_sound(&mut self, a: EClassId, b: EClassId) -> (EClassId, bool) {
        let ra = self.find_mut(a);
        let rb = self.find_mut(b);
        if ra == rb {
            return (ra, false);
        }
        if self.class_effect_mask(ra).is_barrier() || self.class_effect_mask(rb).is_barrier() {
            return (ra, false);
        }
        let merged = self.union_raw(ra, rb);
        (merged, true)
    }

    /// Unconditional union (used internally or when caller already verified equivalence).
    pub fn union(&mut self, a: EClassId, b: EClassId) -> EClassId {
        let ra = self.find_mut(a);
        let rb = self.find_mut(b);
        if ra == rb {
            return ra;
        }
        self.union_raw(ra, rb)
    }

    fn union_raw(&mut self, ra: EClassId, rb: EClassId) -> EClassId {
        let (keep, drop) = if self.class(ra).map_or(0, |c| c.nodes.len())
            >= self.class(rb).map_or(0, |c| c.nodes.len())
        {
            (ra, rb)
        } else {
            (rb, ra)
        };

        self.parent[drop.as_usize()] = keep.0;
        let dropped = self.classes[drop.as_usize()].take();
        if let Some(dcls) = dropped {
            let mut added_bits = 0u16;
            if let Some(Some(kcls)) = self.classes.get_mut(keep.as_usize()) {
                let prev = kcls.effect_mask.bits();
                let merged_bits = prev | dcls.effect_mask.bits();
                added_bits = merged_bits & !prev;
                kcls.effect_mask = EffectMask::from_raw(merged_bits);
                kcls.nodes.extend(dcls.nodes);
                kcls.parents.extend(dcls.parents);
            }
            if added_bits != 0 {
                let parents: Vec<EClassId> = self.classes[keep.as_usize()]
                    .as_ref()
                    .map(|c| c.parents.iter().map(|&(p, _)| p).collect())
                    .unwrap_or_default();
                for p in parents {
                    self.propagate_effect_mask_up(p, added_bits);
                }
            }
        }
        self.pending.push(keep);
        keep
    }

    /// Restore congruence closure after unions.
    pub fn rebuild(&mut self) {
        while !self.pending.is_empty() {
            let todo: Vec<EClassId> = self.pending.drain(..).collect();
            let mut touched_parents = Vec::new();
            let mut seen_classes = HashSet::new();
            for c in todo {
                let rc = self.find_mut(c);
                if !seen_classes.insert(rc) {
                    continue;
                }
                if let Some(cls) = self.classes.get(rc.as_usize()).and_then(|s| s.as_ref()) {
                    touched_parents.extend(cls.parents.iter().map(|&(p, _)| p));
                }
                self.canonicalize_class(rc);
            }

            for p in touched_parents {
                let rp = self.find_mut(p);
                self.canonicalize_class(rp);
            }
        }
    }

    fn canonicalize_class(&mut self, cid: EClassId) {
        let Some(mut cls) = self.classes[cid.as_usize()].take() else {
            return;
        };

        let mut seen_keys: HashMap<ENodeKey, usize> = HashMap::new();
        let mut new_nodes: Vec<ENode> = Vec::new();
        let mut barrier_nodes: Vec<ENode> = Vec::new();
        let mut to_union: Vec<EClassId> = Vec::new();

        for mut node in cls.nodes.drain(..) {
            for ch in &mut node.children {
                *ch = self.find_mut(*ch);
            }
            if is_non_cse_node(&node) {
                barrier_nodes.push(node);
                continue;
            }
            let key = node.canonical_key(|c| self.find(c));
            if let Some(&existing_cls) = self.memo.get(&key) {
                let canon_existing = self.find_mut(existing_cls);
                if canon_existing != cid {
                    to_union.push(canon_existing);
                }
            }
            self.memo.insert(key.clone(), cid);
            if !seen_keys.contains_key(&key) {
                let idx = new_nodes.len();
                seen_keys.insert(key, idx);
                new_nodes.push(node);
            }
        }

        new_nodes.extend(barrier_nodes);
        cls.nodes = new_nodes;

        let mut seen_parents = HashSet::new();
        let mut canon_parents = Vec::with_capacity(cls.parents.len());
        for (p, idx) in cls.parents {
            let rp = self.find_mut(p);
            if seen_parents.insert((rp, idx)) {
                canon_parents.push((rp, idx));
            }
        }
        cls.parents = canon_parents;
        self.classes[cid.as_usize()] = Some(cls);

        for other in to_union {
            let ro = self.find_mut(other);
            let rcid = self.find_mut(cid);
            if ro != rcid
                && !self.class_effect_mask(ro).is_barrier()
                && !self.class_effect_mask(rcid).is_barrier()
            {
                self.union_raw(rcid, ro);
            }
        }
    }
}
