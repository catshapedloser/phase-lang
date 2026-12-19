use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use phase_hir::effect;
use serde::{Deserialize, Serialize};

use crate::ir::{EClassId, ENode, ENodeKey, EffectMask, PhaseOp};

/// Fast, deterministic non-cryptographic hasher (FxHash) for internal e-graph hashconsing
/// and rebuild deduplication. Zero external dependencies, 100% deterministic across runs.
#[derive(Default)]
pub(crate) struct FxHasher {
    hash: u64,
}

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

impl FxHasher {
    #[inline]
    fn add_word(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(FX_K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            self.add_word(w);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u64;
            self.add_word(w);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let w = u16::from_ne_bytes([bytes[0], bytes[1]]) as u64;
            self.add_word(w);
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add_word(b as u64);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_word(i as u64);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_word(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_word(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_word(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_word(i as u64);
    }
}

pub(crate) type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub(crate) type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
pub(crate) type FxHashSet<K> = HashSet<K, FxBuildHasher>;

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
    memo: FxHashMap<ENodeKey, EClassId>,
    pending: Vec<EClassId>,
    mem_epoch: u64,
    node_count: usize,
    live_class_count: usize,
}

impl Default for EGraph {
    fn default() -> Self {
        Self {
            parent: Vec::with_capacity(64),
            classes: Vec::with_capacity(64),
            memo: FxHashMap::with_capacity_and_hasher(64, FxBuildHasher::default()),
            pending: Vec::new(),
            mem_epoch: 1,
            node_count: 0,
            live_class_count: 0,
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
        let mut node_count = 0usize;
        for (i, nodes) in raw_classes.into_iter().enumerate() {
            node_count += nodes.len();
            parent.push(i as u32);
            classes.push(Some(EClass {
                id: EClassId(i as u32),
                nodes,
                parents: Vec::new(),
                effect_mask: EffectMask::PURE_MASK,
            }));
        }
        let live_class_count = classes.len();
        let mut eg = Self {
            parent,
            classes,
            memo: FxHashMap::with_hasher(FxBuildHasher::default()),
            pending: Vec::new(),
            mem_epoch: 1,
            node_count,
            live_class_count,
        };
        eg.recompute_all_effect_masks();
        eg
    }

    #[inline]
    pub fn num_classes(&self) -> usize {
        self.live_class_count
    }

    pub fn total_slots(&self) -> usize {
        self.classes.len()
    }

    #[inline]
    pub fn total_nodes(&self) -> usize {
        self.node_count
    }

    #[inline]
    pub fn find(&self, mut id: EClassId) -> EClassId {
        let len = self.parent.len();
        while (id.0 as usize) < len {
            let p = self.parent[id.0 as usize];
            if p == id.0 {
                break;
            }
            id = EClassId(p);
        }
        id
    }

    /// Iterative single-pass path-halving union-find.
    #[inline]
    pub fn find_mut(&mut self, mut id: EClassId) -> EClassId {
        let len = self.parent.len();
        while (id.0 as usize) < len {
            let p = self.parent[id.0 as usize];
            if p == id.0 {
                break;
            }
            let gp = self.parent[p as usize];
            self.parent[id.0 as usize] = gp;
            id = EClassId(gp);
        }
        id
    }

    #[inline]
    pub fn class(&self, id: EClassId) -> Option<&EClass> {
        let cid = self.find(id);
        self.classes.get(cid.as_usize()).and_then(|c| c.as_ref())
    }

    /// Zero-allocation iterator over all canonical e-classes.
    #[inline]
    pub fn canonical_classes_iter(&self) -> impl Iterator<Item = (EClassId, &EClass)> {
        self.classes
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| {
                slot.as_ref()
                    .filter(|_| self.parent[idx] == idx as u32)
                    .map(|cls| (EClassId(idx as u32), cls))
            })
    }

    pub fn canonical_classes(&self) -> Vec<(EClassId, &EClass)> {
        self.canonical_classes_iter().collect()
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
        // Fast inline path avoids heap allocation for common single-level propagation.
        let root0 = self.find(start);
        let mut inline_buf = [root0; 16];
        let mut inline_len = 0usize;
        let mut spill: Vec<EClassId> = Vec::new();
        {
            let Some(Some(cls)) = self.classes.get_mut(root0.as_usize()) else {
                return;
            };
            let prev = cls.effect_mask.bits();
            let next = prev | add_bits;
            if next == prev {
                return;
            }
            cls.effect_mask = EffectMask::from_raw(next);
            for &(p, _) in &cls.parents {
                if inline_len < inline_buf.len() {
                    inline_buf[inline_len] = p;
                    inline_len += 1;
                } else {
                    spill.push(p);
                }
            }
        }
        while inline_len > 0 || !spill.is_empty() {
            let cid = if let Some(s) = spill.pop() {
                s
            } else {
                inline_len -= 1;
                inline_buf[inline_len]
            };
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
            for &(p, _) in &cls.parents {
                if inline_len < inline_buf.len() {
                    inline_buf[inline_len] = p;
                    inline_len += 1;
                } else {
                    spill.push(p);
                }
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
        // Children are already canonicalized above; no redundant find() needed.
        let key = if non_cse {
            None
        } else {
            let k = node.canonical_key(|c| c);
            if let Some(&existing) = self.memo.get(&k) {
                return self.find_mut(existing);
            }
            Some(k)
        };

        let id = EClassId(self.parent.len() as u32);
        self.parent.push(id.0);

        let mut mask_bits = node.effect_mask.bits();
        for (child_idx, &ch) in node.children.iter().enumerate() {
            if let Some(Some(ch_cls)) = self.classes.get_mut(ch.as_usize()) {
                ch_cls.parents.push((id, child_idx));
                mask_bits |= ch_cls.effect_mask.bits();
            }
        }

        self.classes.push(Some(EClass {
            id,
            nodes: vec![node],
            parents: Vec::new(),
            effect_mask: EffectMask::from_raw(mask_bits),
        }));
        self.node_count += 1;
        self.live_class_count += 1;
        if let Some(k) = key {
            self.memo.insert(k, id);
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
        let ra_barrier = self
            .classes
            .get(ra.as_usize())
            .and_then(|c| c.as_ref())
            .is_some_and(|c| c.effect_mask.is_barrier());
        let rb_barrier = self
            .classes
            .get(rb.as_usize())
            .and_then(|c| c.as_ref())
            .is_some_and(|c| c.effect_mask.is_barrier());
        if ra_barrier || rb_barrier {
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
        let la = self
            .classes
            .get(ra.as_usize())
            .and_then(|c| c.as_ref())
            .map_or(0, |c| c.nodes.len());
        let lb = self
            .classes
            .get(rb.as_usize())
            .and_then(|c| c.as_ref())
            .map_or(0, |c| c.nodes.len());
        let (keep, drop) = if la >= lb
        {
            (ra, rb)
        } else {
            (rb, ra)
        };

        self.parent[drop.as_usize()] = keep.0;
        let dropped = self.classes[drop.as_usize()].take();
        if let Some(dcls) = dropped {
            self.live_class_count -= 1;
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
                let mut inline_parents = [keep; 16];
                let mut inline_len = 0usize;
                let mut spill_parents: Vec<EClassId> = Vec::new();
                if let Some(Some(kcls)) = self.classes.get(keep.as_usize()) {
                    for &(p, _) in &kcls.parents {
                        if inline_len < inline_parents.len() {
                            inline_parents[inline_len] = p;
                            inline_len += 1;
                        } else {
                            spill_parents.push(p);
                        }
                    }
                }
                for &p in &inline_parents[..inline_len] {
                    self.propagate_effect_mask_up(p, added_bits);
                }
                for p in spill_parents {
                    self.propagate_effect_mask_up(p, added_bits);
                }
            }
        }
        self.pending.push(keep);
        keep
    }

    /// Restore congruence closure after unions using reusable scratch buffers
    /// and generation-stamped bit/epoch arrays (zero per-class heap allocations).
    pub fn rebuild(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let mut todo: Vec<EClassId> = Vec::with_capacity(self.pending.len() * 2);
        let mut touched_parents: Vec<EClassId> = Vec::with_capacity(self.pending.len() * 2);
        let mut seen_stamp: Vec<u32> = vec![0u32; self.classes.len()];
        let mut stamp: u32 = 1;

        let mut to_union: Vec<EClassId> = Vec::new();
        let mut seen_keys: FxHashSet<ENodeKey> = FxHashSet::with_hasher(FxBuildHasher::default());
        let mut new_nodes: Vec<ENode> = Vec::new();
        let mut barrier_nodes: Vec<ENode> = Vec::new();

        while !self.pending.is_empty() {
            todo.clear();
            todo.append(&mut self.pending);
            touched_parents.clear();

            if seen_stamp.len() < self.classes.len() {
                seen_stamp.resize(self.classes.len(), 0);
            }
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                seen_stamp.fill(0);
                stamp = 1;
            }
            let cls_stamp = stamp;

            for &c in &todo {
                let rc = self.find_mut(c);
                let idx = rc.as_usize();
                if idx < seen_stamp.len() {
                    if seen_stamp[idx] == cls_stamp {
                        continue;
                    }
                    seen_stamp[idx] = cls_stamp;
                }
                if let Some(cls) = self.classes.get(idx).and_then(|s| s.as_ref()) {
                    touched_parents.extend(cls.parents.iter().map(|&(p, _)| p));
                }
                self.canonicalize_class(
                    rc,
                    &mut to_union,
                    &mut seen_keys,
                    &mut new_nodes,
                    &mut barrier_nodes,
                );
            }

            if seen_stamp.len() < self.classes.len() {
                seen_stamp.resize(self.classes.len(), 0);
            }
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                seen_stamp.fill(0);
                stamp = 1;
            }
            let par_stamp = stamp;

            for &p in &touched_parents {
                let rp = self.find_mut(p);
                let idx = rp.as_usize();
                if idx < seen_stamp.len() {
                    if seen_stamp[idx] == par_stamp {
                        continue;
                    }
                    seen_stamp[idx] = par_stamp;
                }
                self.canonicalize_class(
                    rp,
                    &mut to_union,
                    &mut seen_keys,
                    &mut new_nodes,
                    &mut barrier_nodes,
                );
            }
        }
    }

    fn canonicalize_class(
        &mut self,
        cid: EClassId,
        to_union: &mut Vec<EClassId>,
        seen_keys: &mut FxHashSet<ENodeKey>,
        new_nodes: &mut Vec<ENode>,
        barrier_nodes: &mut Vec<ENode>,
    ) {
        let Some(mut cls) = self.classes[cid.as_usize()].take() else {
            return;
        };

        let old_len = cls.nodes.len();
        to_union.clear();

        if old_len == 1 {
            // Fast path: single-node e-class needs zero seen_keys hashing.
            let mut node = cls.nodes.pop().unwrap();
            for ch in &mut node.children {
                *ch = self.find_mut(*ch);
            }
            if !is_non_cse_node(&node) {
                let key = node.canonical_key(|c| c);
                if let Some(slot) = self.memo.get_mut(&key) {
                    let existing_cls = *slot;
                    *slot = cid;
                    let canon_existing = self.find_mut(existing_cls);
                    if canon_existing != cid {
                        to_union.push(canon_existing);
                    }
                } else {
                    self.memo.insert(key, cid);
                }
            }
            cls.nodes.push(node);
        } else {
            seen_keys.clear();
            if seen_keys.capacity() < old_len {
                seen_keys.reserve(old_len - seen_keys.capacity());
            }
            new_nodes.clear();
            barrier_nodes.clear();

            for mut node in cls.nodes.drain(..) {
                for ch in &mut node.children {
                    *ch = self.find_mut(*ch);
                }
                if is_non_cse_node(&node) {
                    barrier_nodes.push(node);
                    continue;
                }
                let key = node.canonical_key(|c| c);
                if let Some(slot) = self.memo.get_mut(&key) {
                    let existing_cls = *slot;
                    *slot = cid;
                    let canon_existing = self.find_mut(existing_cls);
                    if canon_existing != cid {
                        to_union.push(canon_existing);
                    }
                    if seen_keys.insert(key) {
                        new_nodes.push(node);
                    }
                } else {
                    self.memo.insert(key.clone(), cid);
                    if seen_keys.insert(key) {
                        new_nodes.push(node);
                    }
                }
            }

            new_nodes.append(barrier_nodes);
            let new_len = new_nodes.len();
            self.node_count = self.node_count + new_len - old_len;
            cls.nodes.append(new_nodes);
        }

        // Canonicalize & deduplicate parent pointers without HashSet allocation.
        if cls.parents.len() == 1 {
            cls.parents[0].0 = self.find_mut(cls.parents[0].0);
        } else if cls.parents.len() > 1 {
            for (p, _) in &mut cls.parents {
                *p = self.find_mut(*p);
            }
            cls.parents.sort_unstable();
            cls.parents.dedup();
        }
        self.classes[cid.as_usize()] = Some(cls);

        for &other in to_union.iter() {
            let ro = self.find_mut(other);
            let rcid = self.find_mut(cid);
            if ro != rcid {
                let ro_barrier = self
                    .classes
                    .get(ro.as_usize())
                    .and_then(|c| c.as_ref())
                    .is_some_and(|c| c.effect_mask.is_barrier());
                let rcid_barrier = self
                    .classes
                    .get(rcid.as_usize())
                    .and_then(|c| c.as_ref())
                    .is_some_and(|c| c.effect_mask.is_barrier());
                if !ro_barrier && !rcid_barrier {
                    self.union_raw(rcid, ro);
                }
            }
        }
    }
}
