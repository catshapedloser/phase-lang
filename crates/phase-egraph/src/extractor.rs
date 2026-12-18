use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::cost::{ACCEL_REGIMES, ExecutionTarget, HardwareCostModel, HwRegime, KernelHints};
use crate::egraph::EGraph;
use crate::ir::{EClassId, ENode, EffectMask, PhaseOp, ValueType};

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ExtractError {
    #[error("root e-class {0:?} does not exist in e-graph")]
    MissingRoot(EClassId),
    #[error("e-graph has no acyclic extraction from root {0:?}")]
    NoAcyclicExtraction(EClassId),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedNode {
    pub class_id: EClassId,
    pub op: PhaseOp,
    pub children_indices: Vec<usize>,
    pub children_classes: Vec<EClassId>,
    pub ty: ValueType,
    pub effect_mask: EffectMask,
    pub fast_math: bool,
    pub in_par_reduce: bool,
    pub node_cost: u64,
    pub target: ExecutionTarget,
    pub hir_node: Option<phase_ast::NodeId>,
    pub tile_hint: Option<(u32, u32)>,
    pub shape_hint: Option<(usize, usize, usize)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedDag {
    pub root_class: EClassId,
    pub root_index: usize,
    pub nodes: Vec<ExtractedNode>,
    pub class_choices: HashMap<EClassId, usize>,
    pub total_cost: u64,
    pub greedy_baseline_cost: u64,
    pub acyclic_verified: bool,
}

impl ExtractedDag {
    /// Independent 3-color DFS verification over the materialized `ExtractedDag` nodes.
    pub fn verify_acyclic(&self) -> bool {
        let n = self.nodes.len();
        if n == 0 || self.root_index >= n {
            return false;
        }
        let mut color = vec![0u8; n];
        let mut stack: Vec<(usize, bool)> = Vec::with_capacity(n * 2);
        stack.push((self.root_index, false));
        while let Some((idx, exiting)) = stack.pop() {
            if exiting {
                color[idx] = 2;
                continue;
            }
            match color[idx] {
                2 => continue,
                1 => return false,
                _ => {
                    color[idx] = 1;
                    stack.push((idx, true));
                    for &ch in &self.nodes[idx].children_indices {
                        if ch >= n || color[ch] == 1 {
                            return false;
                        }
                        if color[ch] == 0 {
                            stack.push((ch, false));
                        }
                    }
                }
            }
        }
        true
    }
}

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline(always)]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

struct NormNode {
    op_cost: u64,
    children: Vec<usize>,
    raw_idx: usize,
    regime: HwRegime,
}

struct NormalizedEGraph<'a> {
    eg: &'a EGraph,
    cost_model: &'a HardwareCostModel,
    hints: KernelHints,
    idx_to_class: Vec<EClassId>,
    classes: Vec<Vec<NormNode>>,
    root: usize,
}

impl<'a> NormalizedEGraph<'a> {
    fn build(
        eg: &'a EGraph,
        root_id: EClassId,
        cost_model: &'a HardwareCostModel,
        hints: KernelHints,
    ) -> Result<Self, ExtractError> {
        let canon_root = eg.find(root_id);
        if eg.class(canon_root).is_none() {
            return Err(ExtractError::MissingRoot(root_id));
        }

        let total_slots = eg.total_slots();
        // Collect only e-classes reachable from canon_root (preserving canonical ID order).
        let mut reachable = vec![false; total_slots];
        let mut bfs = Vec::with_capacity(64);
        if (canon_root.as_usize()) < total_slots {
            reachable[canon_root.as_usize()] = true;
            bfs.push(canon_root);
        }
        while let Some(cid) = bfs.pop() {
            if let Some(cls) = eg.class(cid) {
                for enode in &cls.nodes {
                    for &ch in &enode.children {
                        let rc = eg.find(ch);
                        let ridx = rc.as_usize();
                        if ridx < total_slots && !reachable[ridx] {
                            reachable[ridx] = true;
                            bfs.push(rc);
                        }
                    }
                }
            }
        }

        let mut class_to_idx = vec![usize::MAX; total_slots];
        let mut idx_to_class = Vec::with_capacity(64);
        for (cid, _) in eg.canonical_classes_iter() {
            if !reachable[cid.as_usize()] {
                continue;
            }
            let i = idx_to_class.len();
            idx_to_class.push(cid);
            class_to_idx[cid.as_usize()] = i;
        }

        let root = class_to_idx
            .get(canon_root.as_usize())
            .copied()
            .filter(|&v| v != usize::MAX)
            .ok_or(ExtractError::MissingRoot(root_id))?;

        let mut classes = Vec::with_capacity(idx_to_class.len());
        for (cid, cls) in eg.canonical_classes_iter() {
            if !reachable[cid.as_usize()] {
                continue;
            }
            let mut nodes = Vec::with_capacity(cls.nodes.len());
            for (raw_idx, enode) in cls.nodes.iter().enumerate() {
                let mut ch_indices = Vec::with_capacity(enode.children.len());
                let mut all_valid = true;
                for &ch in &enode.children {
                    let c_ch = eg.find(ch);
                    let ch_idx = class_to_idx.get(c_ch.as_usize()).copied().unwrap_or(usize::MAX);
                    if ch_idx != usize::MAX {
                        ch_indices.push(ch_idx);
                    } else {
                        all_valid = false;
                        break;
                    }
                }
                if all_valid {
                    let regime = enode.regime_override.unwrap_or_else(|| {
                        let mut node_hints = hints;
                        if enode.tile_hint.is_some() {
                            node_hints.tile = enode.tile_hint;
                        }
                        if enode.shape_hint.is_some() {
                            node_hints.shape = enode.shape_hint;
                        }
                        node_hints.fast_math |= enode.fast_math;
                        let target = cost_model.select_target(&enode.op, &node_hints);
                        HwRegime::from_target_and_op(target, &enode.op)
                    });
                    nodes.push(NormNode {
                        op_cost: cost_model.node_cost(enode),
                        children: ch_indices,
                        raw_idx,
                        regime,
                    });
                }
            }
            classes.push(nodes);
        }

        Ok(Self {
            eg,
            cost_model,
            hints,
            idx_to_class,
            classes,
            root,
        })
    }

    /// Generational cycle-safe 3-color iterative DFS true DAG cost evaluator.
    /// Avoids `O(n)` zero-fills on every evaluation by using 2 epoch values (`active = e`, `done = e + 1`).
    /// Returns `Some((total_cost, done_mark))` if acyclic, or `None` if any reachable cycle exists.
    #[inline]
    fn dag_cost_checked_gen(
        &self,
        choice: &[usize],
        mark: &mut [u32],
        epoch: &mut u32,
        stack: &mut Vec<(usize, bool)>,
    ) -> Option<(u64, u32)> {
        self.dag_cost_checked_gen_bounded(choice, u64::MAX, mark, epoch, stack)
    }

    /// Bounded generational cycle-safe 3-color iterative DFS true DAG cost evaluator.
    /// Aborts early and returns `None` as soon as `total >= cost_limit` (since all `op_cost >= 0`).
    /// Leaves (`children.is_empty()`) are marked `done` immediately without an exit stack frame.
    #[inline]
    fn dag_cost_checked_gen_bounded(
        &self,
        choice: &[usize],
        cost_limit: u64,
        mark: &mut [u32],
        epoch: &mut u32,
        stack: &mut Vec<(usize, bool)>,
    ) -> Option<(u64, u32)> {
        let active = epoch.wrapping_add(2);
        if active == 0 || active == u32::MAX {
            mark.fill(0);
            *epoch = 1;
        } else {
            *epoch = active;
        }
        let active = *epoch;
        let done = active + 1;

        stack.clear();
        stack.push((self.root, false));
        let mut total = 0u64;

        while let Some((c, exiting)) = stack.pop() {
            if exiting {
                mark[c] = done;
                continue;
            }
            let m = mark[c];
            if m == done {
                continue;
            }
            if m == active {
                return None;
            }
            let ch_idx = choice[c];
            let node = self.classes[c].get(ch_idx)?;
            total = total.saturating_add(node.op_cost);
            if total >= cost_limit {
                return None;
            }
            if node.children.is_empty() {
                mark[c] = done;
                continue;
            }
            mark[c] = active;
            stack.push((c, true));
            for &ch in &node.children {
                let cm = mark[ch];
                if cm == active {
                    return None;
                }
                if cm != done {
                    stack.push((ch, false));
                }
            }
        }
        Some((total, done))
    }

    /// Cycle-safe 3-color iterative DFS true DAG cost evaluator.
    /// Returns `None` if ANY reachable cycle exists in `choice` from `self.root`.
    /// color: 0 = unvisited, 1 = active on path, 2 = finished
    fn dag_cost_checked(
        &self,
        choice: &[usize],
        color: &mut [u8],
        stack: &mut Vec<(usize, bool)>,
    ) -> Option<u64> {
        color.fill(0);
        stack.clear();
        stack.push((self.root, false));
        let mut total = 0u64;

        while let Some((c, exiting)) = stack.pop() {
            if exiting {
                color[c] = 2;
                continue;
            }
            match color[c] {
                2 => continue,
                1 => return None,
                _ => {
                    let ch_idx = choice[c];
                    let node = self.classes[c].get(ch_idx)?;
                    color[c] = 1;
                    total = total.saturating_add(node.op_cost);
                    stack.push((c, true));
                    for &ch in &node.children {
                        if color[ch] == 1 {
                            return None;
                        }
                        if color[ch] == 0 {
                            stack.push((ch, false));
                        }
                    }
                }
            }
        }
        Some(total)
    }

    /// Fixed-point acyclic bottom-up tree saturation (Bellman-Ford over `(cost, depth)`).
    /// Works on arbitrary class ID orderings AND cyclic e-graphs, guaranteed to select an
    /// acyclic extraction whenever one exists (even if op_cost == 0).
    fn bottom_up_acyclic_tree(&self) -> (Vec<Option<u64>>, Vec<usize>) {
        let (cost, _, choice) = self.bottom_up_acyclic_tree_with_depth();
        (cost, choice)
    }

    fn extract_greedy_tree(&self) -> Result<(Vec<usize>, u64), ExtractError> {
        let n = self.classes.len();
        let (_, choice) = self.bottom_up_acyclic_tree();
        let mut color = vec![0u8; n];
        let mut stk = Vec::with_capacity(n * 2);
        let cost = self
            .dag_cost_checked(&choice, &mut color, &mut stk)
            .ok_or_else(|| ExtractError::NoAcyclicExtraction(self.idx_to_class[self.root]))?;
        Ok((choice, cost))
    }

    /// Cycle-Safe R3 Collective Amortized + Basis-Toggle Extractor (core pass).
    fn extract_r3_collective_inner(
        &self,
        consumers: &[Vec<(usize, usize)>],
        tree_costs: &[Option<u64>],
        tree_choice: &[usize],
    ) -> Result<(Vec<usize>, u64, u64), ExtractError> {
        let n = self.classes.len();
        let mut best = tree_choice.to_vec();
        let mut mark = vec![0u32; n];
        let mut epoch = 0u32;
        let mut stk = Vec::with_capacity(n * 2);
        let (greedy_cost, mut reach_done) = self
            .dag_cost_checked_gen(&best, &mut mark, &mut epoch, &mut stk)
            .ok_or_else(|| ExtractError::NoAcyclicExtraction(self.idx_to_class[self.root]))?;
        let mut reach_mark = mark.clone();
        let mut best_cost = greedy_cost;

        // Candidate 2: Worklist-driven fixed-point acyclic fractional amortized seeding
        let mut amort_cost = vec![f64::INFINITY; n];
        let mut amort_depth = vec![usize::MAX; n];
        let mut amort_choice = best.clone();
        let mut frontier: Vec<usize> = (0..n).collect();
        let mut next_frontier: Vec<usize> = Vec::with_capacity(n);
        let mut in_next = vec![false; n];
        for _round in 0..n {
            next_frontier.clear();
            for &c in &frontier {
                let mut improved_c = false;
                for (ni, node) in self.classes[c].iter().enumerate() {
                    let mut valid = true;
                    let mut sc = node.op_cost as f64;
                    let mut max_d = 0usize;
                    for &ch in &node.children {
                        if !amort_cost[ch].is_finite() {
                            valid = false;
                            break;
                        }
                        let denom = (consumers[ch].len().max(1)) as f64;
                        sc += amort_cost[ch] / denom;
                        max_d = max_d.max(amort_depth[ch] + 1);
                    }
                    if !valid || max_d >= n {
                        continue;
                    }
                    if sc + 1e-9 < amort_cost[c]
                        || ((sc - amort_cost[c]).abs() <= 1e-9 && max_d < amort_depth[c])
                    {
                        amort_cost[c] = sc;
                        amort_depth[c] = max_d;
                        amort_choice[c] = ni;
                        improved_c = true;
                    }
                }
                if improved_c {
                    for &(p, _) in &consumers[c] {
                        if !in_next[p] {
                            in_next[p] = true;
                            next_frontier.push(p);
                        }
                    }
                }
            }
            if next_frontier.is_empty() {
                break;
            }
            for &p in &next_frontier {
                in_next[p] = false;
            }
            std::mem::swap(&mut frontier, &mut next_frontier);
        }
        if let Some((ac, adone)) = self.dag_cost_checked_gen(&amort_choice, &mut mark, &mut epoch, &mut stk) {
            if ac < best_cost {
                best = amort_choice;
                best_cost = ac;
                reach_mark.copy_from_slice(&mark);
                reach_done = adone;
            }
        }

        let enode_tree_cost = |p: usize, ni: usize| -> Option<u64> {
            let node = self.classes[p].get(ni)?;
            let mut tc = node.op_cost;
            for &ch in &node.children {
                let cc = tree_costs[ch]?;
                tc = tc.saturating_add(cc);
            }
            Some(tc)
        };

        // Cycle-Guarded Collective Basis-Toggle tunneling moves (skipping unreachable classes!)
        let shared_bases: Vec<usize> = (0..n)
            .filter(|&s| consumers[s].len() >= 2 && tree_costs[s].is_some())
            .collect();
        let mut trial = best.clone();
        for _pass in 0..4 {
            let mut improved = false;
            for &s in &shared_bases {
                // Move 1: Turn OFF shared basis `s` ON for all consumers (if s is already reachable,
                // its marginal cost is 0 and 1-site descent handles individual consumers locally).
                if reach_mark[s] != reach_done
                    && consumers[s]
                        .iter()
                        .any(|&(p, ni)| reach_mark[p] == reach_done && best[p] != ni)
                {
                    trial.clone_from(&best);
                    for &(p, ni) in &consumers[s] {
                        trial[p] = ni;
                    }
                    if let Some((c_on, done_on)) =
                        self.dag_cost_checked_gen_bounded(&trial, best_cost, &mut mark, &mut epoch, &mut stk)
                    {
                        if c_on < best_cost {
                            best.clone_from(&trial);
                            best_cost = c_on;
                            reach_mark.copy_from_slice(&mark);
                            reach_done = done_on;
                            improved = true;
                        }
                    }
                }

                // Move 2: Evict decoy shared basis `s` OFF using bottom-up tree cost ranking
                if reach_mark[s] == reach_done
                    && consumers[s]
                        .iter()
                        .any(|&(p, ni)| reach_mark[p] == reach_done && best[p] == ni)
                {
                    trial.clone_from(&best);
                    let mut changed = false;
                    for &(p, ni) in &consumers[s] {
                        if trial[p] == ni {
                            let mut alt_best = ni;
                            let mut alt_cost: Option<u64> = None;
                            for (cand_i, cand_n) in self.classes[p].iter().enumerate() {
                                if !cand_n.children.contains(&s) {
                                    if let Some(tc) = enode_tree_cost(p, cand_i) {
                                        if alt_cost.is_none_or(|ac| tc < ac) {
                                            alt_cost = Some(tc);
                                            alt_best = cand_i;
                                        }
                                    }
                                }
                            }
                            if alt_best != ni {
                                trial[p] = alt_best;
                                if reach_mark[p] == reach_done {
                                    changed = true;
                                }
                            }
                        }
                    }
                    if changed {
                        if let Some((c_off, done_off)) =
                            self.dag_cost_checked_gen_bounded(&trial, best_cost, &mut mark, &mut epoch, &mut stk)
                        {
                            if c_off < best_cost {
                                best.clone_from(&trial);
                                best_cost = c_off;
                                reach_mark.copy_from_slice(&mark);
                                reach_done = done_off;
                                improved = true;
                            }
                        }
                    }
                }
            }

            // Polish with cycle-guarded single-site descent on reachable classes only
            for c in (0..n).rev() {
                if reach_mark[c] != reach_done {
                    continue;
                }
                let k = self.classes[c].len();
                if k <= 1 {
                    continue;
                }
                let orig = best[c];
                let mut best_local = orig;
                for cand in 0..k {
                    if cand == orig {
                        continue;
                    }
                    let cn = &self.classes[c][cand];
                    let bn = &self.classes[c][best_local];
                    if cn.children.contains(&c)
                        || cn.children.iter().any(|&ch| tree_costs[ch].is_none())
                        || (cn.op_cost >= bn.op_cost
                            && bn.children.iter().all(|ch| cn.children.contains(ch)))
                    {
                        continue;
                    }
                    best[c] = cand;
                    if let Some((cost, done_c)) =
                        self.dag_cost_checked_gen_bounded(&best, best_cost, &mut mark, &mut epoch, &mut stk)
                    {
                        if cost < best_cost {
                            best_cost = cost;
                            best_local = cand;
                            reach_mark.copy_from_slice(&mark);
                            reach_done = done_c;
                            improved = true;
                        }
                    }
                }
                best[c] = best_local;
            }

            if !improved {
                break;
            }
        }

        Ok((best, best_cost, greedy_cost))
    }

    fn build_consumers(&self) -> Vec<Vec<(usize, usize)>> {
        let n = self.classes.len();
        let mut consumers: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
        for (p, nodes) in self.classes.iter().enumerate() {
            for (ni, node) in nodes.iter().enumerate() {
                for (ci, &ch) in node.children.iter().enumerate() {
                    if ch != p && !node.children[..ci].contains(&ch) {
                        consumers[ch].push((p, ni));
                    }
                }
            }
        }
        consumers
    }

    /// Fixed-point acyclic bottom-up tree saturation returning `(Option<cost>, depth, choice)`.
    /// Uses `Option<u64>` instead of `u64::MAX` sentinel so `op_cost == u64::MAX` never collides!
    fn bottom_up_acyclic_tree_with_depth(&self) -> (Vec<Option<u64>>, Vec<usize>, Vec<usize>) {
        let consumers = self.build_consumers();
        self.bottom_up_acyclic_tree_with_depth_consumers(&consumers)
    }

    fn bottom_up_acyclic_tree_with_depth_consumers(
        &self,
        consumers: &[Vec<(usize, usize)>],
    ) -> (Vec<Option<u64>>, Vec<usize>, Vec<usize>) {
        let n = self.classes.len();
        let mut cost: Vec<Option<u64>> = vec![None; n];
        let mut depth = vec![usize::MAX; n];
        let mut choice = vec![0usize; n];
        let mut frontier: Vec<usize> = (0..n).collect();
        let mut next_frontier: Vec<usize> = Vec::with_capacity(n);
        let mut in_next = vec![false; n];

        for _round in 0..n {
            next_frontier.clear();
            for &c in &frontier {
                if self.classes[c].is_empty() {
                    continue;
                }
                let mut improved_c = false;
                for (ni, node) in self.classes[c].iter().enumerate() {
                    let mut valid = true;
                    let mut tc = node.op_cost;
                    let mut max_d = 0usize;
                    for &ch in &node.children {
                        let Some(ch_c) = cost[ch] else {
                            valid = false;
                            break;
                        };
                        tc = tc.saturating_add(ch_c);
                        max_d = max_d.max(depth[ch] + 1);
                    }
                    if !valid || max_d >= n {
                        continue;
                    }
                    let better = match cost[c] {
                        None => true,
                        Some(cur_c) => (tc, max_d) < (cur_c, depth[c]),
                    };
                    if better {
                        cost[c] = Some(tc);
                        depth[c] = max_d;
                        choice[c] = ni;
                        improved_c = true;
                    }
                }
                if improved_c {
                    for &(p, _) in &consumers[c] {
                        if !in_next[p] {
                            in_next[p] = true;
                            next_frontier.push(p);
                        }
                    }
                }
            }
            if next_frontier.is_empty() {
                break;
            }
            for &p in &next_frontier {
                in_next[p] = false;
            }
            std::mem::swap(&mut frontier, &mut next_frontier);
        }
        (cost, depth, choice)
    }

    /// Detects whether multi-regime barrier edges or 2-hop coupled shared barriers exist,
    /// triggering 0-Trig Discrete-Regime Real TN-BP in Hybrid mode only when beneficial.
    fn has_multiregime_or_coupled_barriers(
        &self,
        consumers: &[Vec<(usize, usize)>],
        tree_costs: &[Option<u64>],
    ) -> bool {
        let n = self.classes.len();
        if n < 4 {
            return false;
        }
        let mut has_multi_choice = false;
        let mut accel_mask: u8 = 0;
        let mut has_scalar = false;
        for c in 0..n {
            if tree_costs[c].is_none() {
                continue;
            }
            if self.classes[c].len() >= 2 {
                has_multi_choice = true;
            }
            for nd in &self.classes[c] {
                match nd.regime {
                    HwRegime::Sme2 => accel_mask |= 1,
                    HwRegime::Metal4 => accel_mask |= 2,
                    HwRegime::NeonSoa => accel_mask |= 4,
                    HwRegime::Scalar => has_scalar = true,
                    HwRegime::Neutral => {}
                }
            }
        }
        if !has_multi_choice {
            return false;
        }
        if accel_mask.count_ones() >= 2 || (accel_mask != 0 && has_scalar) {
            return true;
        }
        // Check for 2-hop coupled shared barriers (non-trivial shared basis consumed by
        // another non-trivial shared basis, excluding trivial leaf variables/constants).
        for s in 0..n {
            if consumers[s].len() >= 2 && tree_costs[s].is_some_and(|tc| tc >= 8) {
                if consumers[s]
                    .iter()
                    .any(|&(p, _)| consumers[p].len() >= 2 && tree_costs[p].is_some_and(|tc| tc >= 8))
                {
                    return true;
                }
            }
        }
        false
    }

    /// Compute symmetric graph cost scale so BP temperatures, sector biases, and local
    /// polish slacks remain invariant from toy `[1..150]` graphs up to real `HardwareCostModel`
    /// MatMul (`5000..100000+`) graphs.
    fn compute_cost_scale(&self, tree_costs: &[Option<u64>]) -> (f64, f64) {
        let mut max_tree_f = 0.0f64;
        for tc in tree_costs.iter().flatten() {
            let v = *tc as f64;
            if v.is_finite() && v > max_tree_f {
                max_tree_f = v;
            }
        }
        let cost_scale = (max_tree_f / 120.0).max(1.0);
        (max_tree_f.max(1.0), cost_scale)
    }

    /// Early-exit symmetric `polish_dag_fair`:
    /// - Evaluates all 3 accelerator regimes simultaneously with canonical `(cost, choice)` tie-breaking
    ///   (zero `S_3` order bias).
    /// - Deduplicates post-jump seeds so converged seeds early-exit without redundant passes.
    /// - Skips unreachable shared bases and empty e-classes; uses `i128` deltas & scale-adaptive slacks.
    #[allow(clippy::too_many_arguments)]
    fn polish_dag_fair(
        &self,
        seeds: Vec<(u64, Vec<usize>)>,
        best_demand_scalar: &[f64],
        consumers: &[Vec<(usize, usize)>],
        tree_costs: &[Option<u64>],
        cyc_risk: &[Vec<bool>],
        has_accel_regimes: bool,
        mut best: Vec<usize>,
        mut best_cost: u64,
    ) -> (Vec<usize>, u64) {
        let n = self.classes.len();
        let (_, cost_scale) = self.compute_cost_scale(tree_costs);
        let jump_slack: u64 = ((20.0 * cost_scale).min((u64::MAX / 4) as f64)) as u64;
        let delta_cap: i128 = ((12.0 * cost_scale).min((i64::MAX / 2) as f64)) as i128;
        let two_hop_cap: i128 = ((10.0 * cost_scale).min((i64::MAX / 2) as f64)) as i128;

        let mut mark = vec![0u32; n];
        let mut epoch = 0u32;
        let mut reach_mark = vec![0u32; n];
        let mut stk = Vec::with_capacity(n * 2);
        let mut trial = vec![0usize; n];

        let enode_tree_cost = |p: usize, ni: usize| -> Option<u64> {
            let node = self.classes[p].get(ni)?;
            let mut tc = node.op_cost;
            for &ch in &node.children {
                let cc = tree_costs[ch]?;
                tc = tc.saturating_add(cc);
            }
            Some(tc)
        };

        let mut shared_bases: Vec<usize> = (0..n)
            .filter(|&s| {
                !self.classes[s].is_empty() && consumers[s].len() >= 2 && tree_costs[s].is_some()
            })
            .collect();
        shared_bases.sort_by(|&a, &b| {
            best_demand_scalar[b]
                .total_cmp(&best_demand_scalar[a])
                .then_with(|| consumers[b].len().cmp(&consumers[a].len()))
                .then_with(|| a.cmp(&b))
        });
        shared_bases.truncate(512);

        let mut polished_starts: Vec<Vec<usize>> = Vec::with_capacity(seeds.len());
        let mut cand_consumers: Vec<(usize, usize, i128)> = Vec::new();
        const MAX_POLISH_EVALS_PER_SEED: usize = 16_384;

        for (_, mut cur) in seeds {
            let Some((mut cur_cost, init_done)) =
                self.dag_cost_checked_gen(&cur, &mut mark, &mut epoch, &mut stk)
            else {
                continue;
            };
            reach_mark.copy_from_slice(&mark);
            let mut reach_done = init_done;
            let mut eval_budget = MAX_POLISH_EVALS_PER_SEED;

            // Step 1: Symmetric Discrete-Regime Cluster Jump across [Sme2, Metal4, NeonSoa]
            if has_accel_regimes {
                let mut best_jump_cost = cur_cost;
                let mut best_jump_choice: Option<Vec<usize>> = None;
                let mut best_jump_reach: Option<(Vec<u32>, u32)> = None;
                for target_reg in ACCEL_REGIMES {
                    trial.clone_from(&cur);
                    let mut changed_reachable = false;
                    for c in 0..n {
                        if self.classes[c].is_empty() || trial[c] >= self.classes[c].len() {
                            continue;
                        }
                        let cur_op = self.classes[c][trial[c]].op_cost;
                        let mut best_ni = None;
                        let mut best_op: Option<u64> = None;
                        for (ni, nd) in self.classes[c].iter().enumerate() {
                            if nd.regime == target_reg
                                && !cyc_risk[c][ni]
                                && nd.op_cost <= cur_op.saturating_add(jump_slack)
                                && best_op.is_none_or(|bo| nd.op_cost < bo)
                            {
                                best_op = Some(nd.op_cost);
                                best_ni = Some(ni);
                            }
                        }
                        if let Some(ni) = best_ni {
                            if ni != trial[c] {
                                trial[c] = ni;
                                if reach_mark[c] == reach_done {
                                    changed_reachable = true;
                                }
                            }
                        }
                    }
                    if changed_reachable {
                        if let Some((rc, rdone)) =
                            self.dag_cost_checked_gen(&trial, &mut mark, &mut epoch, &mut stk)
                        {
                            let strictly_better = rc < best_jump_cost
                                || (rc == best_jump_cost
                                    && best_jump_choice
                                        .as_ref()
                                        .is_some_and(|prev| trial < *prev));
                            if strictly_better {
                                best_jump_cost = rc;
                                best_jump_choice = Some(trial.clone());
                                best_jump_reach = Some((mark.clone(), rdone));
                            }
                        }
                    }
                }
                if let Some(jc) = best_jump_choice {
                    cur = jc;
                    cur_cost = best_jump_cost;
                    if let Some((jr, jdone)) = best_jump_reach {
                        reach_mark = jr;
                        reach_done = jdone;
                    }
                }
            }

            // Early-exit: if this exact post-jump configuration was already polished, skip it!
            if polished_starts.iter().any(|prev| prev == &cur) {
                if cur_cost < best_cost || (cur_cost == best_cost && cur < best) {
                    best_cost = cur_cost;
                    best = cur;
                }
                continue;
            }
            polished_starts.push(cur.clone());

            // Step 2: Bounded Early-Exit Selective Basis-Toggle + 2-Hop Coupled Tunnel + Decoy Evict + 1-Site
            for _pass in 0..4 {
                if eval_budget == 0 {
                    break;
                }
                let mut improved = false;

                for &s in &shared_bases {
                    if eval_budget == 0 {
                        break;
                    }
                    cand_consumers.clear();
                    let mut any_reach_consumer = false;
                    for &(p, ni) in &consumers[s] {
                        if self.classes[p].is_empty()
                            || cur[p] >= self.classes[p].len()
                            || cyc_risk[p][ni]
                        {
                            continue;
                        }
                        let cur_node_cost = self.classes[p][cur[p]].op_cost as i128;
                        let new_node_cost = self.classes[p][ni].op_cost as i128;
                        let delta_local = new_node_cost - cur_node_cost;
                        if delta_local <= delta_cap {
                            if reach_mark[p] == reach_done {
                                any_reach_consumer = true;
                            }
                            cand_consumers.push((p, ni, delta_local));
                        }
                    }
                    if cand_consumers.len() >= 2 && any_reach_consumer {
                        let s_best_ni = self.classes[s]
                            .iter()
                            .enumerate()
                            .filter(|&(ni, _)| !cyc_risk[s][ni])
                            .min_by_key(|&(ni, nd)| (nd.op_cost, ni))
                            .map(|(ni, _)| ni)
                            .unwrap_or(cur[s]);

                        // If `s` is already reachable and unchanged, there is no sharing barrier to tunnel through.
                        let s_needs_tunnel = reach_mark[s] != reach_done || s_best_ni != cur[s];
                        if s_needs_tunnel {
                            trial.clone_from(&cur);
                            let mut any_reach_diff =
                                reach_mark[s] == reach_done && s_best_ni != trial[s];
                            trial[s] = s_best_ni;
                            for &(p, ni, _) in &cand_consumers {
                                if trial[p] != ni {
                                    trial[p] = ni;
                                    if reach_mark[p] == reach_done {
                                        any_reach_diff = true;
                                    }
                                }
                            }
                            if any_reach_diff && eval_budget > 0 {
                                eval_budget -= 1;
                                if let Some((c_on, done_on)) =
                                    self.dag_cost_checked_gen_bounded(&trial, cur_cost, &mut mark, &mut epoch, &mut stk)
                                {
                                    if c_on < cur_cost {
                                        cur.clone_from(&trial);
                                        cur_cost = c_on;
                                        reach_mark.copy_from_slice(&mark);
                                        reach_done = done_on;
                                        improved = true;
                                    }
                                }
                            }

                            // 2-Hop Coupled Tunnel (only when u is also OFF or switching)
                            if s_best_ni < self.classes[s].len() {
                                for &u in &self.classes[s][s_best_ni].children {
                                    if eval_budget == 0 {
                                        break;
                                    }
                                    if consumers[u].len() >= 2 && reach_mark[u] != reach_done {
                                        trial.clone_from(&cur);
                                        let mut diff2 =
                                            reach_mark[s] == reach_done && s_best_ni != trial[s];
                                        trial[s] = s_best_ni;
                                        for &(p, ni, _) in &cand_consumers {
                                            if trial[p] != ni {
                                                trial[p] = ni;
                                                if reach_mark[p] == reach_done {
                                                    diff2 = true;
                                                }
                                            }
                                        }
                                        for &(p2, ni2) in &consumers[u] {
                                            if !self.classes[p2].is_empty()
                                                && trial[p2] < self.classes[p2].len()
                                                && !cyc_risk[p2][ni2]
                                                && trial[p2] != ni2
                                            {
                                                let cur_op = self.classes[p2][trial[p2]].op_cost as i128;
                                                let new_op = self.classes[p2][ni2].op_cost as i128;
                                                if new_op - cur_op <= two_hop_cap {
                                                    trial[p2] = ni2;
                                                    if reach_mark[p2] == reach_done {
                                                        diff2 = true;
                                                    }
                                                }
                                            }
                                        }
                                        if diff2 && eval_budget > 0 {
                                        eval_budget -= 1;
                                        if let Some((c_2hop, done_2hop)) =
                                            self.dag_cost_checked_gen_bounded(&trial, cur_cost, &mut mark, &mut epoch, &mut stk)
                                        {
                                            if c_2hop < cur_cost {
                                                cur.clone_from(&trial);
                                                cur_cost = c_2hop;
                                                reach_mark.copy_from_slice(&mark);
                                                reach_done = done_2hop;
                                                improved = true;
                                            }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Move 2: Evict decoy basis `s` OFF (early-exit if `s` is not reachable!)
                    if reach_mark[s] == reach_done && eval_budget > 0 {
                        trial.clone_from(&cur);
                        let mut changed = false;
                        for &(p, ni) in &consumers[s] {
                            if trial[p] == ni {
                                let mut alt_best = ni;
                                let mut alt_cost: Option<u64> = None;
                                for (ci, cn) in self.classes[p].iter().enumerate() {
                                    if !cn.children.contains(&s) && !cyc_risk[p][ci] {
                                        if let Some(tc) = enode_tree_cost(p, ci) {
                                            if alt_cost.is_none_or(|ac| tc < ac) {
                                                alt_cost = Some(tc);
                                                alt_best = ci;
                                            }
                                        }
                                    }
                                }
                                if alt_best != ni {
                                    trial[p] = alt_best;
                                    if reach_mark[p] == reach_done {
                                        changed = true;
                                    }
                                }
                            }
                        }
                        if changed {
                            eval_budget -= 1;
                            if let Some((c_off, done_off)) =
                                self.dag_cost_checked_gen_bounded(&trial, cur_cost, &mut mark, &mut epoch, &mut stk)
                            {
                                if c_off < cur_cost {
                                    cur.clone_from(&trial);
                                    cur_cost = c_off;
                                    reach_mark.copy_from_slice(&mark);
                                    reach_done = done_off;
                                    improved = true;
                                }
                            }
                        }
                    }
                }

                // Reachable 1-site coordinate descent
                for c in (0..n).rev() {
                    if eval_budget == 0 {
                        break;
                    }
                    if reach_mark[c] != reach_done {
                        continue;
                    }
                    let k = self.classes[c].len();
                    if k <= 1 {
                        continue;
                    }
                    let orig = cur[c];
                    let mut best_local = orig;
                    for cand in 0..k {
                        if cand == orig || eval_budget == 0 {
                            continue;
                        }
                        if cyc_risk[c][cand] {
                            continue;
                        }
                        let cn = &self.classes[c][cand];
                        let bn = &self.classes[c][best_local];
                        if cn.op_cost >= bn.op_cost
                            && bn.children.iter().all(|ch| cn.children.contains(ch))
                        {
                            continue;
                        }
                        eval_budget -= 1;
                        cur[c] = cand;
                        if let Some((cost, done_c)) =
                            self.dag_cost_checked_gen_bounded(&cur, cur_cost, &mut mark, &mut epoch, &mut stk)
                        {
                            if cost < cur_cost {
                                cur_cost = cost;
                                best_local = cand;
                                reach_mark.copy_from_slice(&mark);
                                reach_done = done_c;
                                improved = true;
                            }
                        }
                    }
                    cur[c] = best_local;
                }

                if !improved {
                    break;
                }
            }

            if cur_cost < best_cost || (cur_cost == best_cost && cur < best) {
                best_cost = cur_cost;
                best = cur;
            }
        }

        (best, best_cost)
    }

    /// Wave 2A 0-Trig Discrete-Regime Real TN-BP (`RealScalarCond`) + Early-Exit `polish_dag_fair`.
    /// Uses per-regime RNG seed resets so all 3 accelerator sector sweeps receive the exact
    /// same RNG stream, guaranteeing exact bit-for-bit structural `S_3` permutation invariance!
    fn extract_real_tnbp_inner(
        &self,
        consumers: &[Vec<(usize, usize)>],
        tree_costs: &[Option<u64>],
        tree_depth: &[usize],
        tree_choice: &[usize],
        do_polish: bool,
        seed: u64,
    ) -> Result<(Vec<usize>, u64, u64), ExtractError> {
        let n = self.classes.len();
        let (max_tree_f, cost_scale) = self.compute_cost_scale(tree_costs);
        let mut tnbp_mark = vec![0u32; n];
        let mut tnbp_epoch = 0u32;
        let mut stk = Vec::with_capacity(n * 2);
        let mut best = tree_choice.to_vec();
        let (greedy_cost, _) = self
            .dag_cost_checked_gen(&best, &mut tnbp_mark, &mut tnbp_epoch, &mut stk)
            .ok_or_else(|| ExtractError::NoAcyclicExtraction(self.idx_to_class[self.root]))?;
        let mut best_cost = greedy_cost;

        let mut order_bu: Vec<usize> = (0..n)
            .filter(|&c| tree_costs[c].is_some() && !self.classes[c].is_empty())
            .collect();
        order_bu.sort_by_key(|&c| (tree_depth[c], c));

        // Exact static cycle-trap mask per (c, ni)
        let mut cyc_risk: Vec<Vec<bool>> = Vec::with_capacity(n);
        let mut mark = vec![0u32; n];
        let mut mark_epoch = 0u32;
        let mut qbuf = Vec::with_capacity(64);
        let mut has_accel_regimes = false;
        for c in 0..n {
            let mut flags = vec![false; self.classes[c].len()];
            for (ni, node) in self.classes[c].iter().enumerate() {
                if node.regime.is_accel() {
                    has_accel_regimes = true;
                }
                let mut risky = false;
                for &ch in &node.children {
                    if ch == c || tree_costs[ch].is_none() {
                        risky = true;
                        break;
                    }
                    // tree_choice strictly decreases tree_depth at every hop, so ch cannot reach c
                    // whenever tree_depth[ch] < tree_depth[c].
                    if tree_depth[ch] <= tree_depth[c] {
                        continue;
                    }
                    mark_epoch = mark_epoch.wrapping_add(1);
                    if mark_epoch == 0 {
                        mark.fill(0);
                        mark_epoch = 1;
                    }
                    qbuf.clear();
                    qbuf.push(ch);
                    mark[ch] = mark_epoch;
                    while let Some(u) = qbuf.pop() {
                        if u == c {
                            risky = true;
                            break;
                        }
                        if self.classes[u].is_empty() || tree_choice[u] >= self.classes[u].len() {
                            continue;
                        }
                        for &nxt in &self.classes[u][tree_choice[u]].children {
                            if nxt == c {
                                risky = true;
                                break;
                            }
                            if mark[nxt] != mark_epoch {
                                mark[nxt] = mark_epoch;
                                qbuf.push(nxt);
                            }
                        }
                        if risky {
                            break;
                        }
                    }
                    if risky {
                        break;
                    }
                }
                flags[ni] = risky;
            }
            cyc_risk.push(flags);
        }

        let mut ext_visited = vec![0u8; n];
        let mut ext_dfs: Vec<(usize, bool)> = Vec::with_capacity(n * 2);
        let mut ext_valid_idx: Vec<(usize, f64)> = Vec::with_capacity(16);
        let mut extract_acyclic_from_probs =
            |probs: &[Vec<f64>], sample_rng: Option<&mut SplitMix64>, out_choice: &mut [usize]| {
                out_choice.copy_from_slice(tree_choice);
                ext_visited.fill(0);
                ext_dfs.clear();
                ext_dfs.push((self.root, false));
                let mut rng_opt = sample_rng;
                let visited = &mut ext_visited;
                let dfs = &mut ext_dfs;
                let valid_idx = &mut ext_valid_idx;

                while let Some((c, exiting)) = dfs.pop() {
                    if exiting {
                        visited[c] = 2;
                        continue;
                    }
                    if visited[c] != 0 {
                        continue;
                    }
                    visited[c] = 1;
                    let nodes = &self.classes[c];
                    if nodes.is_empty() {
                        continue;
                    }
                    valid_idx.clear();
                    let mut weight_sum = 0.0f64;
                    for (ni, node) in nodes.iter().enumerate() {
                        let ok = node.children.iter().all(|&ch| {
                            ch != c && visited[ch] != 1 && tree_costs[ch].is_some()
                        });
                        if ok {
                            let w = probs[c][ni].max(1e-12);
                            valid_idx.push((ni, w));
                            weight_sum += w;
                        }
                    }
                    let picked = if valid_idx.is_empty() {
                        tree_choice[c]
                    } else if let Some(ref mut rng) = rng_opt {
                        let mut u = rng.next_f64() * weight_sum;
                        let mut pick = valid_idx[0].0;
                        for &(ni, w) in valid_idx.iter() {
                            u -= w;
                            if u <= 0.0 {
                                pick = ni;
                                break;
                            }
                        }
                        pick
                    } else {
                        valid_idx
                            .iter()
                            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                            .map(|&(ni, _)| ni)
                            .unwrap_or(tree_choice[c])
                    };
                    out_choice[c] = picked;
                    dfs.push((c, true));
                    for &ch in &nodes[picked].children {
                        if visited[ch] == 0 {
                            dfs.push((ch, false));
                        }
                    }
                }
            };

        // 5 sweeps: unbiased + 3 symmetric accelerator sectors (IDENTICAL per-regime RNG seed!) + soft beta.
        // When no accelerator regimes exist, collapse the 3 identical sector sweeps into a single beta sweep.
        let sweeps: Vec<(Option<HwRegime>, f64, f64, u64)> = if has_accel_regimes {
            vec![
                (None, 0.0, 0.24, seed ^ 0x517C_C1B7_2722_0A95),
                (Some(HwRegime::Sme2), 0.45, 0.26, seed ^ 0xA076_1D64_78BD_642F),
                (Some(HwRegime::Metal4), 0.45, 0.26, seed ^ 0xA076_1D64_78BD_642F),
                (Some(HwRegime::NeonSoa), 0.45, 0.26, seed ^ 0xA076_1D64_78BD_642F),
                (None, 0.0, 0.14, seed ^ 0xE703_7ED1_A0B4_28DB),
            ]
        } else {
            vec![
                (None, 0.0, 0.24, seed ^ 0x517C_C1B7_2722_0A95),
                (None, 0.0, 0.14, seed ^ 0xE703_7ED1_A0B4_28DB),
            ]
        };

        let mut cand_choice = vec![0usize; n];
        let mut best_demand_scalar = vec![0.0f64; n];
        let mut top_candidates: Vec<(u64, Vec<usize>)> = Vec::with_capacity(sweeps.len());
        let mut raw_best_cost = best_cost;
        let mut raw_best = best.clone();

        let n_iters = if n > 4096 { 8usize } else { 16usize };
        let mut d_scalar = vec![0.0f64; n];
        let mut nd_scalar = vec![0.0f64; n];

        for &(target_sector, sector_bias, beta_final, sweep_seed) in &sweeps {
            // Reset per-regime RNG seed identically for every accelerator regime -> exact S_3 symmetry!
            let mut sweep_rng = SplitMix64(sweep_seed);

            let mut probs: Vec<Vec<f64>> = self
                .classes
                .iter()
                .enumerate()
                .map(|(c, nodes)| {
                    let valid_cnt = (0..nodes.len()).filter(|&ni| !cyc_risk[c][ni]).count().max(1);
                    (0..nodes.len())
                        .map(|ni| if !cyc_risk[c][ni] { 1.0 / valid_cnt as f64 } else { 0.0 })
                        .collect()
                })
                .collect();

            d_scalar.fill(0.0);
            d_scalar[self.root] = 1.0;

            for _wave in 0..4 {
                nd_scalar.fill(0.0);
                nd_scalar[self.root] = 1.0;
                for p in 0..n {
                    let dp = d_scalar[p].min(64.0);
                    if dp < 1e-6 {
                        continue;
                    }
                    for (ni, node) in self.classes[p].iter().enumerate() {
                        if cyc_risk[p][ni] {
                            continue;
                        }
                        let w = dp * probs[p][ni];
                        if w < 1e-6 {
                            continue;
                        }
                        for &ch in &node.children {
                            nd_scalar[ch] += w;
                        }
                    }
                }
                for c in 0..n {
                    d_scalar[c] = nd_scalar[c].min(64.0);
                }
            }

            let invalid_cost = (max_tree_f * 16.0).max(1e6);
            let mut class_cost: Vec<f64> = tree_costs
                .iter()
                .map(|tc| tc.map(|v| v as f64).unwrap_or(invalid_cost))
                .collect();

            for iter in 0..n_iters {
                let frac = (iter + 1) as f64 / n_iters as f64;
                let beta = (0.015 + (beta_final - 0.015) * frac * frac) / cost_scale;

                // Bottom-up 0-trig contraction (scale-invariant temperatures & exact cycle exclusion)
                for &c in &order_bu {
                    let nodes = &self.classes[c];
                    let k = nodes.len();
                    if k == 0 {
                        continue;
                    }
                    let any_safe = (0..k).any(|ni| !cyc_risk[c][ni]);
                    let mut eff_costs = [0.0f64; 16];
                    let mut eff_vec = if k > 16 { Vec::with_capacity(k) } else { Vec::new() };
                    let mut min_ec = f64::INFINITY;

                    for (ni, node) in nodes.iter().enumerate() {
                        let mut ec = node.op_cost as f64;
                        if cyc_risk[c][ni] {
                            ec += invalid_cost;
                        }
                        for &ch in &node.children {
                            let share = d_scalar[ch].max(1.0);
                            ec += class_cost[ch] / share;
                        }
                        if let Some(sec) = target_sector {
                            if sector_bias > 0.0 && node.regime != HwRegime::Neutral {
                                let factor = if node.regime == sec {
                                    0.0
                                } else if node.regime == HwRegime::Scalar {
                                    1.0
                                } else {
                                    1.5
                                };
                                ec += sector_bias * 24.0 * cost_scale * factor;
                            }
                        }
                        if (!any_safe || !cyc_risk[c][ni]) && ec < min_ec {
                            min_ec = ec;
                        }
                        if k <= 16 {
                            eff_costs[ni] = ec;
                        } else {
                            eff_vec.push(ec);
                        }
                    }

                    let mut z_prob = 0.0f64;
                    let mut avg_cost = 0.0f64;
                    for ni in 0..k {
                        let p = if any_safe && cyc_risk[c][ni] {
                            0.0
                        } else {
                            let ec = if k <= 16 { eff_costs[ni] } else { eff_vec[ni] };
                            (-beta * (ec - min_ec)).clamp(-80.0, 0.0).exp()
                        };
                        probs[c][ni] = p;
                        z_prob += p;
                    }
                    let inv_z = 1.0 / z_prob.max(1e-30);
                    for ni in 0..k {
                        probs[c][ni] *= inv_z;
                        if probs[c][ni] > 0.0 {
                            let ec = if k <= 16 { eff_costs[ni] } else { eff_vec[ni] };
                            avg_cost += probs[c][ni] * ec;
                        }
                    }
                    class_cost[c] = 0.30 * class_cost[c] + 0.70 * avg_cost;
                }

                // Top-down scalar demand propagation
                nd_scalar.fill(0.0);
                nd_scalar[self.root] = 1.0;
                for p in 0..n {
                    let dp = d_scalar[p].min(64.0);
                    if dp < 1e-6 {
                        continue;
                    }
                    for (ni, node) in self.classes[p].iter().enumerate() {
                        if cyc_risk[p][ni] {
                            continue;
                        }
                        let w = dp * probs[p][ni];
                        if w < 1e-6 {
                            continue;
                        }
                        for &ch in &node.children {
                            nd_scalar[ch] += w;
                        }
                    }
                }
                for c in 0..n {
                    d_scalar[c] = (0.40 * d_scalar[c] + 0.60 * nd_scalar[c]).min(64.0);
                }
            }

            // Extract deterministic MAP + 3 Gibbs samples with canonical tie-breaking
            let mut sweep_best_c: Option<u64> = None;
            let mut sweep_best_ch = Vec::new();

            extract_acyclic_from_probs(&probs, None, &mut cand_choice);
            if let Some((c_map, _)) = self.dag_cost_checked_gen(&cand_choice, &mut tnbp_mark, &mut tnbp_epoch, &mut stk) {
                let better_sweep = match sweep_best_c {
                    None => true,
                    Some(sc) => {
                        c_map < sc
                            || (c_map == sc && (sweep_best_ch.is_empty() || cand_choice < sweep_best_ch))
                    }
                };
                if better_sweep {
                    sweep_best_c = Some(c_map);
                    sweep_best_ch = cand_choice.clone();
                }
                if c_map < raw_best_cost || (c_map == raw_best_cost && cand_choice < raw_best) {
                    raw_best_cost = c_map;
                    raw_best.clone_from(&cand_choice);
                    best_demand_scalar.copy_from_slice(&d_scalar);
                }
            }
            for _s in 0..3 {
                extract_acyclic_from_probs(&probs, Some(&mut sweep_rng), &mut cand_choice);
                if let Some((c_smp, _)) = self.dag_cost_checked_gen(&cand_choice, &mut tnbp_mark, &mut tnbp_epoch, &mut stk) {
                    let better_sweep = match sweep_best_c {
                        None => true,
                        Some(sc) => {
                            c_smp < sc
                                || (c_smp == sc
                                    && (sweep_best_ch.is_empty() || cand_choice < sweep_best_ch))
                        }
                    };
                    if better_sweep {
                        sweep_best_c = Some(c_smp);
                        sweep_best_ch = cand_choice.clone();
                    }
                    if c_smp < raw_best_cost || (c_smp == raw_best_cost && cand_choice < raw_best) {
                        raw_best_cost = c_smp;
                        raw_best.clone_from(&cand_choice);
                        best_demand_scalar.copy_from_slice(&d_scalar);
                    }
                }
            }
            if let Some(sc) = sweep_best_c {
                if !sweep_best_ch.is_empty() {
                    top_candidates.push((sc, sweep_best_ch));
                }
            }
        }

        if raw_best_cost < best_cost || (raw_best_cost == best_cost && raw_best < best) {
            best_cost = raw_best_cost;
            best.clone_from(&raw_best);
        }

        // Canonical (cost, choice) sort -> 100% independent of accelerator sweep order!
        top_candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut seeds: Vec<(u64, Vec<usize>)> = Vec::new();
        for (c, ch) in top_candidates {
            if seeds.len() >= 5 {
                break;
            }
            if seeds.iter().all(|(_, prev)| prev != &ch) {
                seeds.push((c, ch));
            }
        }
        if seeds.is_empty() {
            seeds.push((best_cost, best.clone()));
        }

        if !do_polish {
            return Ok((best, best_cost, greedy_cost));
        }

        let (polished, polished_cost) = self.polish_dag_fair(
            seeds,
            &best_demand_scalar,
            consumers,
            tree_costs,
            &cyc_risk,
            has_accel_regimes,
            best,
            best_cost,
        );
        Ok((polished, polished_cost, greedy_cost))
    }

    /// Hybrid Wave 2A Production Extractor:
    /// Runs `R3 Collective` first; triggers 0-Trig Discrete-Regime Real TN-BP + early-exit
    /// `polish_dag_fair` whenever multi-regime or 2-hop coupled barrier edges exist, taking
    /// `min(R3, Real-ScalarCond)`.
    fn extract_collective_amortized(&self) -> Result<(Vec<usize>, u64, u64), ExtractError> {
        let consumers = self.build_consumers();
        let (tree_costs, tree_depth, tree_choice) = self.bottom_up_acyclic_tree_with_depth_consumers(&consumers);
        let (r3_choice, r3_cost, greedy_cost) =
            self.extract_r3_collective_inner(&consumers, &tree_costs, &tree_choice)?;

        if !self.has_multiregime_or_coupled_barriers(&consumers, &tree_costs) {
            return Ok((r3_choice, r3_cost, greedy_cost));
        }

        let (tnbp_choice, tnbp_cost, _) = self.extract_real_tnbp_inner(
            &consumers,
            &tree_costs,
            &tree_depth,
            &tree_choice,
            true,
            0x517C_C1B7_2722_0A95,
        )?;

        if tnbp_cost < r3_cost || (tnbp_cost == r3_cost && tnbp_choice < r3_choice) {
            Ok((tnbp_choice, tnbp_cost, greedy_cost))
        } else {
            Ok((r3_choice, r3_cost, greedy_cost))
        }
    }

    fn materialize_dag(
        &self,
        choice: &[usize],
        total_cost: u64,
        greedy_baseline_cost: u64,
    ) -> Result<ExtractedDag, ExtractError> {
        let n = self.classes.len();
        let mut color = vec![0u8; n];
        let mut postorder = Vec::new();
        let mut stack = vec![(self.root, false)];

        while let Some((c, exiting)) = stack.pop() {
            if exiting {
                if color[c] != 2 {
                    color[c] = 2;
                    postorder.push(c);
                }
                continue;
            }
            match color[c] {
                2 => continue,
                1 => return Err(ExtractError::NoAcyclicExtraction(self.idx_to_class[self.root])),
                _ => {
                    color[c] = 1;
                    stack.push((c, true));
                    let node = &self.classes[c][choice[c]];
                    for &ch in node.children.iter().rev() {
                        if color[ch] == 1 {
                            return Err(ExtractError::NoAcyclicExtraction(
                                self.idx_to_class[self.root],
                            ));
                        }
                        if color[ch] == 0 {
                            stack.push((ch, false));
                        }
                    }
                }
            }
        }

        let mut idx_map = vec![usize::MAX; n];
        let mut nodes = Vec::with_capacity(postorder.len());
        let mut class_choices = HashMap::with_capacity(postorder.len());

        for (out_idx, &c) in postorder.iter().enumerate() {
            idx_map[c] = out_idx;
            let norm_node = &self.classes[c][choice[c]];
            let cid = self.idx_to_class[c];
            let raw_cls = self
                .eg
                .class(cid)
                .ok_or(ExtractError::MissingRoot(cid))?;
            let enode: &ENode = &raw_cls.nodes[norm_node.raw_idx];
            class_choices.insert(cid, norm_node.raw_idx);

            let children_indices = norm_node
                .children
                .iter()
                .map(|&ch| idx_map[ch])
                .collect::<Vec<_>>();
            let children_classes = norm_node
                .children
                .iter()
                .map(|&ch| self.idx_to_class[ch])
                .collect::<Vec<_>>();

            let mut node_hints = self.hints;
            if enode.tile_hint.is_some() {
                node_hints.tile = enode.tile_hint;
            }
            if enode.shape_hint.is_some() {
                node_hints.shape = enode.shape_hint;
            }
            node_hints.fast_math |= enode.fast_math;

            let target = self.cost_model.select_target(&enode.op, &node_hints);

            nodes.push(ExtractedNode {
                class_id: cid,
                op: enode.op.clone(),
                children_indices,
                children_classes,
                ty: enode.ty,
                effect_mask: enode.effect_mask,
                fast_math: enode.fast_math,
                in_par_reduce: enode.in_par_reduce,
                node_cost: norm_node.op_cost,
                target,
                hir_node: enode.hir_node,
                tile_hint: enode.tile_hint,
                shape_hint: enode.shape_hint,
            });
        }

        let root_index = idx_map[self.root];
        let mut dag = ExtractedDag {
            root_class: self.idx_to_class[self.root],
            root_index,
            nodes,
            class_choices,
            total_cost,
            greedy_baseline_cost,
            acyclic_verified: false,
        };
        dag.acyclic_verified = dag.verify_acyclic();
        if !dag.acyclic_verified {
            return Err(ExtractError::NoAcyclicExtraction(self.idx_to_class[self.root]));
        }
        Ok(dag)
    }
}

/// Extract an optimal 100%-acyclic DAG from `eg` rooted at `root` using the
/// Hybrid `R3 Collective` + 0-Trig Discrete-Regime Real TN-BP + early-exit `polish_dag_fair`
/// extractor.
pub fn extract_collective_amortized(
    eg: &EGraph,
    root: EClassId,
    cost_model: &HardwareCostModel,
    hints: KernelHints,
) -> Result<ExtractedDag, ExtractError> {
    let norm = NormalizedEGraph::build(eg, root, cost_model, hints)?;
    let (choice, best_cost, greedy_cost) = norm.extract_collective_amortized()?;
    norm.materialize_dag(&choice, best_cost, greedy_cost)
}

/// Extract using pure R3 Collective Amortized + Basis-Toggle (without Real TN-BP),
/// exposed for direct head-to-head benchmarking against Hybrid Real TN-BP.
pub fn extract_r3_collective_only(
    eg: &EGraph,
    root: EClassId,
    cost_model: &HardwareCostModel,
    hints: KernelHints,
) -> Result<ExtractedDag, ExtractError> {
    let norm = NormalizedEGraph::build(eg, root, cost_model, hints)?;
    let consumers = norm.build_consumers();
    let (tree_costs, _, tree_choice) = norm.bottom_up_acyclic_tree_with_depth_consumers(&consumers);
    let (choice, best_cost, greedy_cost) =
        norm.extract_r3_collective_inner(&consumers, &tree_costs, &tree_choice)?;
    norm.materialize_dag(&choice, best_cost, greedy_cost)
}

/// Extract directly using 0-Trig Discrete-Regime Real TN-BP (`RealScalarCond`) with
/// per-regime RNG seed resets (exact structural `S_3` symmetry) and optional early-exit
/// `polish_dag_fair`.
pub fn extract_real_tnbp(
    eg: &EGraph,
    root: EClassId,
    cost_model: &HardwareCostModel,
    hints: KernelHints,
    do_polish: bool,
    seed: u64,
) -> Result<ExtractedDag, ExtractError> {
    let norm = NormalizedEGraph::build(eg, root, cost_model, hints)?;
    let consumers = norm.build_consumers();
    let (tree_costs, tree_depth, tree_choice) = norm.bottom_up_acyclic_tree_with_depth_consumers(&consumers);
    let (choice, best_cost, greedy_cost) = norm.extract_real_tnbp_inner(
        &consumers,
        &tree_costs,
        &tree_depth,
        &tree_choice,
        do_polish,
        seed,
    )?;
    norm.materialize_dag(&choice, best_cost, greedy_cost)
}

/// Baseline cycle-safe greedy bottom-up tree extraction for cost-delta comparison.
pub fn extract_greedy_tree(
    eg: &EGraph,
    root: EClassId,
    cost_model: &HardwareCostModel,
    hints: KernelHints,
) -> Result<ExtractedDag, ExtractError> {
    let norm = NormalizedEGraph::build(eg, root, cost_model, hints)?;
    let (choice, greedy_cost) = norm.extract_greedy_tree()?;
    norm.materialize_dag(&choice, greedy_cost, greedy_cost)
}
