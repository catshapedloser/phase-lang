use crate::{Tensor, TensorError, ffi};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContractionObjective {
    MinFlops,
    MinMemory,
    Balanced,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContractionStep {
    pub left: usize,
    pub right: usize,
    pub out_id: usize,
    pub out_axes: Vec<usize>,
    pub out_dims: Vec<usize>,
    pub flops: u64,
    pub out_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContractionPlan {
    pub steps: Vec<ContractionStep>,
    pub total_flops: u64,
    pub peak_bytes: usize,
    pub output_axes: Vec<usize>,
    pub output_dims: Vec<usize>,
}

#[derive(Clone)]
struct NodeSpec {
    id: usize,
    axes: Vec<usize>,
    dims: Vec<usize>,
    bytes: usize,
}

fn validate_and_collect(
    inputs: &[(&[usize], &[usize])],
    output_axes: &[usize],
) -> Result<(Vec<NodeSpec>, BTreeMap<usize, usize>), TensorError> {
    if inputs.is_empty() {
        return Err(TensorError::new("plan_contraction requires >= 1 input tensor"));
    }
    let mut axis_dims: BTreeMap<usize, usize> = BTreeMap::new();
    let mut nodes = Vec::with_capacity(inputs.len());

    for (idx, &(axes, dims)) in inputs.iter().enumerate() {
        if axes.len() != dims.len() {
            return Err(TensorError::new(format!(
                "input {idx}: axes len {} != dims len {}",
                axes.len(),
                dims.len()
            )));
        }
        let mut numel: usize = 1;
        for (&ax, &d) in axes.iter().zip(dims.iter()) {
            if let Some(&prev) = axis_dims.get(&ax) {
                if prev != d {
                    return Err(TensorError::new(format!(
                        "axis {ax} dimension mismatch: {prev} vs {d}"
                    )));
                }
            } else {
                axis_dims.insert(ax, d);
            }
            numel = numel
                .checked_mul(d)
                .ok_or_else(|| TensorError::new("contraction tensor element count overflow"))?;
        }
        nodes.push(NodeSpec {
            id: idx,
            axes: axes.to_vec(),
            dims: dims.to_vec(),
            bytes: numel * std::mem::size_of::<f32>(),
        });
    }

    for &ax in output_axes {
        if !axis_dims.contains_key(&ax) {
            return Err(TensorError::new(format!(
                "output axis {ax} not present in any input tensor"
            )));
        }
    }
    Ok((nodes, axis_dims))
}

fn pair_result(
    a_axes: &[usize],
    b_axes: &[usize],
    keep_set: &BTreeSet<usize>,
    axis_dims: &BTreeMap<usize, usize>,
) -> (Vec<usize>, Vec<usize>, u64, usize) {
    let mut union_axes = Vec::new();
    let mut in_a = Vec::new();
    let mut in_b = Vec::new();

    for &ax in a_axes {
        if let Some(pos) = union_axes.iter().position(|&x| x == ax) {
            in_a[pos] = true;
        } else {
            union_axes.push(ax);
            in_a.push(true);
            in_b.push(false);
        }
    }
    for &ax in b_axes {
        if let Some(pos) = union_axes.iter().position(|&x| x == ax) {
            in_b[pos] = true;
        } else {
            union_axes.push(ax);
            in_a.push(false);
            in_b.push(true);
        }
    }

    let mut flops: u64 = 1;
    let mut has_contracted = false;
    let mut out_axes = Vec::new();
    let mut out_dims = Vec::new();
    let mut out_elems: usize = 1;

    for (i, &ax) in union_axes.iter().enumerate() {
        let d = axis_dims[&ax];
        flops = flops.saturating_mul(d as u64);
        if in_a[i] && in_b[i] {
            has_contracted = true;
        }
        if !(in_a[i] && in_b[i]) || keep_set.contains(&ax) {
            out_axes.push(ax);
            out_dims.push(d);
            out_elems = out_elems.saturating_mul(d);
        }
    }
    let eff_flops = if has_contracted {
        flops.saturating_mul(2)
    } else {
        flops
    };
    (
        out_axes,
        out_dims,
        eff_flops,
        out_elems.saturating_mul(std::mem::size_of::<f32>()),
    )
}

fn objective_key(flops: u64, peak_bytes: usize, obj: ContractionObjective) -> (u64, u64) {
    match obj {
        ContractionObjective::MinFlops => (flops, peak_bytes as u64),
        ContractionObjective::MinMemory => (peak_bytes as u64, flops),
        ContractionObjective::Balanced => (
            flops.saturating_add((peak_bytes as u64).saturating_mul(16)),
            flops,
        ),
    }
}

pub fn plan_contraction(
    inputs: &[(&[usize], &[usize])],
    output_axes: &[usize],
    objective: ContractionObjective,
) -> Result<ContractionPlan, TensorError> {
    let (nodes, axis_dims) = validate_and_collect(inputs, output_axes)?;
    let n = nodes.len();
    let out_dims: Vec<usize> = output_axes.iter().map(|ax| axis_dims[ax]).collect();

    if n == 1 {
        return Ok(ContractionPlan {
            steps: Vec::new(),
            total_flops: 0,
            peak_bytes: nodes[0].bytes,
            output_axes: output_axes.to_vec(),
            output_dims: out_dims,
        });
    }

    // Exact dynamic programming over subset masks for K <= 10
    if n <= 10 {
        let total_masks = 1usize << n;
        let out_set: BTreeSet<usize> = output_axes.iter().copied().collect();

        #[derive(Clone)]
        struct DpEntry {
            total_flops: u64,
            peak_bytes: usize,
            live_bytes: usize,
            axes: Vec<usize>,
            dims: Vec<usize>,
            left_mask: usize,
            right_mask: usize,
        }

        let mut dp: Vec<Option<DpEntry>> = vec![None; total_masks];
        let mut init_live = 0usize;
        for (i, node) in nodes.iter().enumerate() {
            init_live += node.bytes;
            // Deduplicate self-repeated axes for single-node descriptor
            let mut axes = Vec::new();
            let mut dims = Vec::new();
            for (&ax, &d) in node.axes.iter().zip(node.dims.iter()) {
                if !axes.contains(&ax) {
                    axes.push(ax);
                    dims.push(d);
                }
            }
            dp[1usize << i] = Some(DpEntry {
                total_flops: 0,
                peak_bytes: node.bytes,
                live_bytes: node.bytes,
                axes,
                dims,
                left_mask: 0,
                right_mask: 0,
            });
        }

        for mask in 1usize..total_masks {
            if (mask & (mask - 1)) == 0 {
                continue;
            }
            // Axes needed outside `mask`: output_axes U axes of tensors not in `mask`
            let mut keep_set = out_set.clone();
            for (i, node) in nodes.iter().enumerate() {
                if (mask & (1usize << i)) == 0 {
                    for &ax in &node.axes {
                        keep_set.insert(ax);
                    }
                }
            }

            let mut best: Option<DpEntry> = None;
            let mut sub = (mask - 1) & mask;
            while sub > 0 {
                let comp = mask ^ sub;
                if sub < comp {
                    if let (Some(l), Some(r)) = (&dp[sub], &dp[comp]) {
                        let (o_axes, o_dims, step_flops, out_bytes) =
                            pair_result(&l.axes, &r.axes, &keep_set, &axis_dims);
                        let tot_flops = l.total_flops.saturating_add(r.total_flops).saturating_add(step_flops);
                        let step_live = l.live_bytes + r.live_bytes + out_bytes;
                        let peak = l.peak_bytes.max(r.peak_bytes).max(step_live);
                        let cand = DpEntry {
                            total_flops: tot_flops,
                            peak_bytes: peak,
                            live_bytes: out_bytes,
                            axes: o_axes,
                            dims: o_dims,
                            left_mask: sub,
                            right_mask: comp,
                        };
                        let replace = match &best {
                            None => true,
                            Some(b) => {
                                objective_key(cand.total_flops, cand.peak_bytes, objective)
                                    < objective_key(b.total_flops, b.peak_bytes, objective)
                            }
                        };
                        if replace {
                            best = Some(cand);
                        }
                    }
                }
                sub = (sub - 1) & mask;
            }
            dp[mask] = best;
        }

        let full_mask = total_masks - 1;
        let root = dp[full_mask]
            .as_ref()
            .ok_or_else(|| TensorError::new("DP failed to find contraction path"))?;

        fn emit_steps(
            mask: usize,
            dp: &[Option<DpEntry>],
            next_id: &mut usize,
            steps: &mut Vec<ContractionStep>,
            nodes: &[NodeSpec],
            out_set: &BTreeSet<usize>,
            axis_dims: &BTreeMap<usize, usize>,
        ) -> usize {
            if (mask & (mask - 1)) == 0 {
                return mask.trailing_zeros() as usize;
            }
            let e = dp[mask].as_ref().unwrap();
            let lid = emit_steps(e.left_mask, dp, next_id, steps, nodes, out_set, axis_dims);
            let rid = emit_steps(e.right_mask, dp, next_id, steps, nodes, out_set, axis_dims);
            let out_id = *next_id;
            *next_id += 1;

            let mut keep_set = out_set.clone();
            for (i, node) in nodes.iter().enumerate() {
                if (mask & (1usize << i)) == 0 {
                    for &ax in &node.axes {
                        keep_set.insert(ax);
                    }
                }
            }
            let l_entry = dp[e.left_mask].as_ref().unwrap();
            let r_entry = dp[e.right_mask].as_ref().unwrap();
            let (_, _, step_flops, out_bytes) =
                pair_result(&l_entry.axes, &r_entry.axes, &keep_set, axis_dims);

            steps.push(ContractionStep {
                left: lid,
                right: rid,
                out_id,
                out_axes: e.axes.clone(),
                out_dims: e.dims.clone(),
                flops: step_flops,
                out_bytes,
            });
            out_id
        }

        let mut steps = Vec::with_capacity(n - 1);
        let mut next_id = n;
        emit_steps(
            full_mask,
            &dp,
            &mut next_id,
            &mut steps,
            &nodes,
            &out_set,
            &axis_dims,
        );

        let peak_bytes = root.peak_bytes.max(init_live);
        return Ok(ContractionPlan {
            steps,
            total_flops: root.total_flops,
            peak_bytes,
            output_axes: output_axes.to_vec(),
            output_dims: out_dims,
        });
    }

    // Greedy planner with lookahead for K > 10
    let mut active = nodes;
    let mut live_bytes: usize = active.iter().map(|x| x.bytes).sum();
    let mut peak_bytes = live_bytes;
    let mut total_flops: u64 = 0;
    let mut steps = Vec::with_capacity(n - 1);
    let mut next_id = n;

    while active.len() > 1 {
        let mut best_pair = (0usize, 1usize);
        let mut best_key = (u64::MAX, u64::MAX);
        let mut best_res = (Vec::new(), Vec::new(), 0u64, 0usize);

        for i in 0..active.len() {
            for j in (i + 1)..active.len() {
                let mut keep_set: BTreeSet<usize> = output_axes.iter().copied().collect();
                for (m, node) in active.iter().enumerate() {
                    if m != i && m != j {
                        for &ax in &node.axes {
                            keep_set.insert(ax);
                        }
                    }
                }
                let (o_axes, o_dims, flops, out_bytes) =
                    pair_result(&active[i].axes, &active[j].axes, &keep_set, &axis_dims);
                let key = objective_key(flops, out_bytes, objective);
                if key < best_key {
                    best_key = key;
                    best_pair = (i, j);
                    best_res = (o_axes, o_dims, flops, out_bytes);
                }
            }
        }

        let (bi, bj) = best_pair;
        let (o_axes, o_dims, step_flops, out_bytes) = best_res;
        let out_id = next_id;
        next_id += 1;

        peak_bytes = peak_bytes.max(live_bytes + out_bytes);
        live_bytes = live_bytes - active[bi].bytes - active[bj].bytes + out_bytes;
        peak_bytes = peak_bytes.max(live_bytes);
        total_flops = total_flops.saturating_add(step_flops);

        steps.push(ContractionStep {
            left: active[bi].id,
            right: active[bj].id,
            out_id,
            out_axes: o_axes.clone(),
            out_dims: o_dims.clone(),
            flops: step_flops,
            out_bytes,
        });

        active[bi] = NodeSpec {
            id: out_id,
            axes: o_axes,
            dims: o_dims,
            bytes: out_bytes,
        };
        active.remove(bj);
    }

    Ok(ContractionPlan {
        steps,
        total_flops,
        peak_bytes,
        output_axes: output_axes.to_vec(),
        output_dims: out_dims,
    })
}

fn permute_offset_rust(
    mut linear_idx: usize,
    perm_axes: &[usize],
    contract_axes: &[usize],
    perm_first: bool,
    dims: &[usize],
    strides: &[usize],
) -> usize {
    let mut coord = vec![0usize; dims.len()];
    if perm_first {
        for &ax in contract_axes.iter().rev() {
            let d = dims[ax].max(1);
            coord[ax] = linear_idx % d;
            linear_idx /= d;
        }
        for &ax in perm_axes.iter().rev() {
            let d = dims[ax].max(1);
            coord[ax] = linear_idx % d;
            linear_idx /= d;
        }
    } else {
        for &ax in perm_axes.iter().rev() {
            let d = dims[ax].max(1);
            coord[ax] = linear_idx % d;
            linear_idx /= d;
        }
        for &ax in contract_axes.iter().rev() {
            let d = dims[ax].max(1);
            coord[ax] = linear_idx % d;
            linear_idx /= d;
        }
    }
    let mut off = 0usize;
    for (i, &c) in coord.iter().enumerate() {
        off += c * strides[i];
    }
    off
}

pub(crate) fn contract_pair_f32(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    axes_a: &[usize],
    axes_b: &[usize],
) -> Result<Tensor<f32>, TensorError> {
    if axes_a.len() != axes_b.len() {
        return Err(TensorError::new("contract: axes length mismatch"));
    }
    let mut used_a = vec![false; a.rank()];
    let mut used_b = vec![false; b.rank()];
    let mut k_dim = 1usize;
    for (&aa, &ab) in axes_a.iter().zip(axes_b.iter()) {
        if aa >= a.rank() || ab >= b.rank() || used_a[aa] || used_b[ab] {
            return Err(TensorError::new("contract: invalid or duplicate contraction axis"));
        }
        if a.dims()[aa] != b.dims()[ab] {
            return Err(TensorError::new("contract: contracted axis dimension mismatch"));
        }
        used_a[aa] = true;
        used_b[ab] = true;
        k_dim *= a.dims()[aa];
    }

    let mut free_a = Vec::new();
    let mut free_b = Vec::new();
    let mut out_dims = Vec::new();
    let mut m_dim = 1usize;
    let mut n_dim = 1usize;
    for (i, &u) in used_a.iter().enumerate() {
        if !u {
            free_a.push(i);
            out_dims.push(a.dims()[i]);
            m_dim *= a.dims()[i];
        }
    }
    for (i, &u) in used_b.iter().enumerate() {
        if !u {
            free_b.push(i);
            out_dims.push(b.dims()[i]);
            n_dim *= b.dims()[i];
        }
    }

    let mut out = Tensor::<f32>::zeros(&out_dims)?;
    if m_dim == 0 || n_dim == 0 || k_dim == 0 {
        return Ok(out);
    }

    let a_flat = a.as_flat();
    let b_flat = b.as_flat();
    let mut a_mat = vec![0.0f32; m_dim * k_dim];
    let mut b_mat = vec![0.0f32; k_dim * n_dim];
    for (idx, dst) in a_mat.iter_mut().enumerate() {
        *dst = a_flat[permute_offset_rust(idx, &free_a, axes_a, true, a.dims(), a.strides())];
    }
    for (idx, dst) in b_mat.iter_mut().enumerate() {
        *dst = b_flat[permute_offset_rust(idx, &free_b, axes_b, false, b.dims(), b.strides())];
    }

    unsafe {
        ffi::phase_sme2_sgemm(
            a_mat.as_ptr(),
            b_mat.as_ptr(),
            out.as_flat_mut().as_mut_ptr(),
            m_dim,
            n_dim,
            k_dim,
        );
    }
    Ok(out)
}

pub(crate) fn contract_pair_f64(
    a: &Tensor<f64>,
    b: &Tensor<f64>,
    axes_a: &[usize],
    axes_b: &[usize],
) -> Result<Tensor<f64>, TensorError> {
    if axes_a.len() != axes_b.len() {
        return Err(TensorError::new("contract: axes length mismatch"));
    }
    let mut used_a = vec![false; a.rank()];
    let mut used_b = vec![false; b.rank()];
    let mut k_dim = 1usize;
    for (&aa, &ab) in axes_a.iter().zip(axes_b.iter()) {
        if aa >= a.rank() || ab >= b.rank() || used_a[aa] || used_b[ab] {
            return Err(TensorError::new("contract: invalid or duplicate contraction axis"));
        }
        if a.dims()[aa] != b.dims()[ab] {
            return Err(TensorError::new("contract: contracted axis dimension mismatch"));
        }
        used_a[aa] = true;
        used_b[ab] = true;
        k_dim *= a.dims()[aa];
    }

    let mut free_a = Vec::new();
    let mut free_b = Vec::new();
    let mut out_dims = Vec::new();
    let mut m_dim = 1usize;
    let mut n_dim = 1usize;
    for (i, &u) in used_a.iter().enumerate() {
        if !u {
            free_a.push(i);
            out_dims.push(a.dims()[i]);
            m_dim *= a.dims()[i];
        }
    }
    for (i, &u) in used_b.iter().enumerate() {
        if !u {
            free_b.push(i);
            out_dims.push(b.dims()[i]);
            n_dim *= b.dims()[i];
        }
    }

    let mut out = Tensor::<f64>::zeros(&out_dims)?;
    if m_dim == 0 || n_dim == 0 || k_dim == 0 {
        return Ok(out);
    }

    let a_flat = a.as_flat();
    let b_flat = b.as_flat();
    let mut a_mat = vec![0.0f64; m_dim * k_dim];
    let mut b_mat = vec![0.0f64; k_dim * n_dim];
    for (idx, dst) in a_mat.iter_mut().enumerate() {
        *dst = a_flat[permute_offset_rust(idx, &free_a, axes_a, true, a.dims(), a.strides())];
    }
    for (idx, dst) in b_mat.iter_mut().enumerate() {
        *dst = b_flat[permute_offset_rust(idx, &free_b, axes_b, false, b.dims(), b.strides())];
    }

    unsafe {
        ffi::phase_sme2_dgemm(
            a_mat.as_ptr(),
            b_mat.as_ptr(),
            out.as_flat_mut().as_mut_ptr(),
            m_dim,
            n_dim,
            k_dim,
        );
    }
    Ok(out)
}

fn reduce_and_align_tensor<T: Clone + Default + Copy + std::ops::Add<Output = T> + std::ops::Mul<Output = T>>(
    t: &Tensor<T>,
    in_axes: &[usize],
    target_axes: &[usize],
    axis_dims: &BTreeMap<usize, usize>,
) -> Result<Tensor<T>, TensorError> {
    let target_dims: Vec<usize> = target_axes.iter().map(|ax| axis_dims[ax]).collect();
    let mut out = Tensor::<T>::zeros(&target_dims)?;
    let total = t.numel();
    let src = t.as_flat();
    let out_strides = out.strides().to_vec();
    let dst = out.as_flat_mut();

    for lin in 0..total {
        let mut rem = lin;
        let mut coords: BTreeMap<usize, usize> = BTreeMap::new();
        let mut diag_ok = true;
        for pos in (0..t.rank()).rev() {
            let d = t.dims()[pos].max(1);
            let c = rem % d;
            rem /= d;
            let ax = in_axes[pos];
            if let Some(&prev) = coords.get(&ax) {
                if prev != c {
                    diag_ok = false;
                    break;
                }
            } else {
                coords.insert(ax, c);
            }
        }
        if !diag_ok {
            continue;
        }
        let mut out_off = 0usize;
        for (p, &ax) in target_axes.iter().enumerate() {
            out_off += coords[&ax] * out_strides[p];
        }
        dst[out_off] = dst[out_off] + src[lin];
    }
    Ok(out)
}

fn contract_two_with_axes<T: Clone + Default + Copy + std::ops::Add<Output = T> + std::ops::Mul<Output = T>>(
    a: &Tensor<T>,
    a_axes: &[usize],
    b: &Tensor<T>,
    b_axes: &[usize],
    out_axes: &[usize],
    axis_dims: &BTreeMap<usize, usize>,
    use_f32_sme2: bool,
) -> Result<Tensor<T>, TensorError> {
    // Check if `a_axes` and `b_axes` have no self-duplicates and `out_axes` does not retain a contracted axis.
    let a_unique: BTreeSet<usize> = a_axes.iter().copied().collect();
    let b_unique: BTreeSet<usize> = b_axes.iter().copied().collect();
    let out_set: BTreeSet<usize> = out_axes.iter().copied().collect();
    let no_retained_shared = a_unique
        .intersection(&b_unique)
        .all(|ax| !out_set.contains(ax));

    if a_unique.len() == a_axes.len() && b_unique.len() == b_axes.len() && no_retained_shared {
        let mut c_a = Vec::new();
        let mut c_b = Vec::new();
        let mut natural_axes = Vec::new();
        for (i, &ax) in a_axes.iter().enumerate() {
            if let Some(j) = b_axes.iter().position(|&bx| bx == ax) {
                c_a.push(i);
                c_b.push(j);
            } else {
                natural_axes.push(ax);
            }
        }
        for &bx in b_axes {
            if !a_unique.contains(&bx) {
                natural_axes.push(bx);
            }
        }

        if use_f32_sme2 {
            let a_f32: &Tensor<f32> = unsafe { &*(a as *const Tensor<T> as *const Tensor<f32>) };
            let b_f32: &Tensor<f32> = unsafe { &*(b as *const Tensor<T> as *const Tensor<f32>) };
            let nat = contract_pair_f32(a_f32, b_f32, &c_a, &c_b)?;
            let nat_t: &Tensor<T> = unsafe { &*(&nat as *const Tensor<f32> as *const Tensor<T>) };
            if natural_axes == out_axes {
                return Ok(nat_t.clone());
            }
            return reduce_and_align_tensor(nat_t, &natural_axes, out_axes, axis_dims);
        } else {
            let a_f64: &Tensor<f64> = unsafe { &*(a as *const Tensor<T> as *const Tensor<f64>) };
            let b_f64: &Tensor<f64> = unsafe { &*(b as *const Tensor<T> as *const Tensor<f64>) };
            let nat = contract_pair_f64(a_f64, b_f64, &c_a, &c_b)?;
            let nat_t: &Tensor<T> = unsafe { &*(&nat as *const Tensor<f64> as *const Tensor<T>) };
            if natural_axes == out_axes {
                return Ok(nat_t.clone());
            }
            return reduce_and_align_tensor(nat_t, &natural_axes, out_axes, axis_dims);
        }
    }

    // General fallback supporting trace/Hadamard/kept contracted axes
    let out_dims: Vec<usize> = out_axes.iter().map(|ax| axis_dims[ax]).collect();
    let mut out = Tensor::<T>::zeros(&out_dims)?;
    let mut all_axes = BTreeSet::new();
    for &ax in a_axes.iter().chain(b_axes.iter()).chain(out_axes.iter()) {
        all_axes.insert(ax);
    }
    let loop_axes: Vec<usize> = all_axes.into_iter().collect();
    let loop_dims: Vec<usize> = loop_axes.iter().map(|ax| axis_dims[ax]).collect();
    let total_iters: usize = loop_dims.iter().product();

    let a_flat = a.as_flat();
    let b_flat = b.as_flat();
    let out_strides = out.strides().to_vec();
    let dst = out.as_flat_mut();

    let mut coords = vec![0usize; loop_axes.len()];
    for _ in 0..total_iters {
        let mut a_off = 0usize;
        for (p, &ax) in a_axes.iter().enumerate() {
            let pos = loop_axes.binary_search(&ax).unwrap();
            a_off += coords[pos] * a.strides()[p];
        }
        let mut b_off = 0usize;
        for (p, &ax) in b_axes.iter().enumerate() {
            let pos = loop_axes.binary_search(&ax).unwrap();
            b_off += coords[pos] * b.strides()[p];
        }
        let mut o_off = 0usize;
        for (p, &ax) in out_axes.iter().enumerate() {
            let pos = loop_axes.binary_search(&ax).unwrap();
            o_off += coords[pos] * out_strides[p];
        }
        dst[o_off] = dst[o_off] + a_flat[a_off] * b_flat[b_off];

        for k in (0..coords.len()).rev() {
            coords[k] += 1;
            if coords[k] < loop_dims[k] {
                break;
            }
            coords[k] = 0;
        }
    }
    Ok(out)
}

fn execute_einsum<T: Clone + Default + Copy + std::ops::Add<Output = T> + std::ops::Mul<Output = T>>(
    tensors: &[&Tensor<T>],
    input_axes: &[&[usize]],
    output_axes: &[usize],
    objective: ContractionObjective,
    use_f32_sme2: bool,
) -> Result<Tensor<T>, TensorError> {
    if tensors.len() != input_axes.len() || tensors.is_empty() {
        return Err(TensorError::new("einsum: mismatched tensor/axes count"));
    }
    let specs: Vec<(&[usize], &[usize])> = input_axes
        .iter()
        .zip(tensors.iter())
        .map(|(&ax, t)| (ax, t.dims()))
        .collect();
    let plan = plan_contraction(&specs, output_axes, objective)?;
    let (_, axis_dims) = validate_and_collect(&specs, output_axes)?;

    if tensors.len() == 1 {
        return reduce_and_align_tensor(tensors[0], input_axes[0], output_axes, &axis_dims);
    }

    let mut live: BTreeMap<usize, (Tensor<T>, Vec<usize>)> = BTreeMap::new();
    for (i, (&t, &ax)) in tensors.iter().zip(input_axes.iter()).enumerate() {
        live.insert(i, (t.clone(), ax.to_vec()));
    }

    let mut last_id = 0usize;
    for step in &plan.steps {
        let (lt, lax) = live.remove(&step.left).unwrap();
        let (rt, rax) = live.remove(&step.right).unwrap();
        let out_t = contract_two_with_axes(
            &lt,
            &lax,
            &rt,
            &rax,
            &step.out_axes,
            &axis_dims,
            use_f32_sme2,
        )?;
        last_id = step.out_id;
        live.insert(step.out_id, (out_t, step.out_axes.clone()));
    }

    let (res, res_axes) = live.remove(&last_id).unwrap();
    if res_axes == output_axes {
        Ok(res)
    } else {
        reduce_and_align_tensor(&res, &res_axes, output_axes, &axis_dims)
    }
}

pub fn einsum_f32(
    tensors: &[&Tensor<f32>],
    input_axes: &[&[usize]],
    output_axes: &[usize],
    objective: ContractionObjective,
) -> Result<Tensor<f32>, TensorError> {
    execute_einsum(tensors, input_axes, output_axes, objective, true)
}

pub fn einsum_f64(
    tensors: &[&Tensor<f64>],
    input_axes: &[&[usize]],
    output_axes: &[usize],
    objective: ContractionObjective,
) -> Result<Tensor<f64>, TensorError> {
    execute_einsum(tensors, input_axes, output_axes, objective, false)
}
