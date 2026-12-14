pub fn pagerank_step(
  row_ptr: &[usize],
  col_idx: &[usize],
  out_deg: &[f64],
  rank: &mut [f64],
  damping: f64,
) -> f64
  requires row_ptr.len == rank.len + 1 && out_deg.len == rank.len
{
  let n = rank.len
  region r {
    let next = alloc<f64>(n) in r
    par for u in 0..n {
      let mut sum = 0.0
      for e in row_ptr[u]..row_ptr[u + 1] {
        let v = col_idx[e]
        sum += rank[v] / out_deg[v]
      }
      next[u] = (1.0 - damping) / (n as f64) + damping * sum
    }
    par reduce(+, 0.0) for u in 0..n {
      let d = next[u] - rank[u]
      rank[u] = next[u]
      if d < 0.0 { -d } else { d }
    }
  }
}
