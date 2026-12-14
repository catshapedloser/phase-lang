pub fn precompute_contrib(rank: &[f64], out_deg: &[f64], contrib: &mut [f64], n: usize)
  requires rank.len == n && out_deg.len == n && contrib.len == n
{
  par for v in 0..n {
    contrib[v] = rank[v] / out_deg[v]
  }
}

pub fn pagerank_pull_fused(
  row_ptr: &[usize],
  col_idx: &[usize],
  contrib: &[f64],
  rank_in: &[f64],
  rank_out: &mut [f64],
  damping: f64,
  n: usize,
) -> f64
  requires row_ptr.len == n + 1 && contrib.len == n && rank_in.len == n && rank_out.len == n
{
  let base = (1.0 - damping) / (n as f64)
  par reduce(+, 0.0) for u in 0..n {
    let e0 = row_ptr[u]
    let e1 = row_ptr[u + 1]
    assert e1 <= col_idx.len
    let mut sum = 0.0
    for e in e0..e1 {
      let v = col_idx[e]
      sum += contrib[v]
    }
    let nx = base + damping * sum
    let d = nx - rank_in[u]
    rank_out[u] = nx
    if d < 0.0 { -d } else { d }
  }
}

pub fn init_graph_edges(row_ptr: &[usize], col_idx: &mut [usize], n: usize)
  requires row_ptr.len == n + 1
{
  for u in 0..n {
    let e0 = row_ptr[u]
    let e1 = row_ptr[u + 1]
    assert e1 <= col_idx.len
    let mut k: usize = 0
    for e in e0..e1 {
      col_idx[e] = (u * 2654435761usize + k * 40503usize + 17usize) % n
      k += 1
    }
  }
}

pub fn main() {
  let n: usize = 3000000
  let m: usize = 31000000
  region r {
    let row_ptr = alloc<usize>(n + 1) in r
    let col_idx = alloc<usize>(m) in r
    let out_deg = alloc<f64>(n) in r
    let rank_a = alloc<f64>(n) in r
    let rank_b = alloc<f64>(n) in r
    let contrib = alloc<f64>(n) in r

    let mut acc_e: usize = 0
    for u in 0..n {
      row_ptr[u] = acc_e
      let deg: usize = if u % 3usize == 0usize { 11usize } else { 10usize }
      acc_e += deg
    }
    row_ptr[n] = acc_e
    assert acc_e == m

    init_graph_edges(row_ptr, col_idx, n)
    for v in 0..n {
      out_deg[v] = 0.0
      rank_a[v] = 1.0 / (n as f64)
    }
    for e in 0..m {
      let v = col_idx[e]
      out_deg[v] += 1.0
    }
    for v in 0..n {
      if out_deg[v] < 1.0 {
        out_deg[v] = 1.0
      }
    }

    let damping = 0.85
    // 2 warmup steps (1 round-trip ping-pong)
    precompute_contrib(rank_a, out_deg, contrib, n)
    let _w0 = pagerank_pull_fused(row_ptr, col_idx, contrib, rank_a, rank_b, damping, n)
    precompute_contrib(rank_b, out_deg, contrib, n)
    let _w1 = pagerank_pull_fused(row_ptr, col_idx, contrib, rank_b, rank_a, damping, n)

    // 6 steady-state iterations (3 round-trips -> rank_a holds final)
    let mut last_diff = 0.0
    let iters: usize = 6
    let t0 = now_ns()
    for _it in 0..3 {
      precompute_contrib(rank_a, out_deg, contrib, n)
      let _d0 = pagerank_pull_fused(row_ptr, col_idx, contrib, rank_a, rank_b, damping, n)
      precompute_contrib(rank_b, out_deg, contrib, n)
      last_diff = pagerank_pull_fused(row_ptr, col_idx, contrib, rank_b, rank_a, damping, n)
    }
    let t1 = now_ns()

    let mut chk = 0.0
    let mut u_chk: usize = 0
    while u_chk < n {
      chk += rank_a[u_chk]
      u_chk += 1021usize
    }
    let per_iter_ms = ((t1 - t0) as f64) / 1000000.0 / (iters as f64)
    print_f64(per_iter_ms)
    print_f64(last_diff)
    print_f64(chk)
  }
}
