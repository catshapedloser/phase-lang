pub fn csr_pagerank_pull(row_ptr: &[usize], col_idx: &[usize], edge_w: &[f32], contrib0: &[f32], contrib1: &[f32], contrib2: &[f32], contrib3: &[f32], next0: &mut [f32], next1: &mut [f32], next2: &mut [f32], next3: &mut [f32], n: usize, damping: f32)
  requires row_ptr.len == n + 1 && contrib0.len == n && contrib1.len == n && contrib2.len == n && contrib3.len == n && next0.len == n && next1.len == n && next2.len == n && next3.len == n
{
  let base = (1.0f32 - damping) / n as f32
  par for u in 0..n {
    let mut s0 = 0.0f32
    let mut s1 = 0.0f32
    let mut s2 = 0.0f32
    let mut s3 = 0.0f32
    for e in row_ptr[u]..row_ptr[u + 1] {
      let v = col_idx[e]
      let w = edge_w[e]
      let c0_v = contrib0[v]
      let c1_v = contrib1[v]
      let c2_v = contrib2[v]
      let c3_v = contrib3[v]
      let inv_w = 1.0f32 / (1.0f32 + w * 0.25f32)
      let w2 = w * w * 0.125f32
      s0 += c0_v * inv_w + c1_v * w2
      s1 += c1_v * inv_w + c2_v * w2
      s2 += c2_v * inv_w + c3_v * w2
      s3 += c3_v * inv_w + c0_v * w2
    }
    let mut x0 = base + damping * (s0 + 0.0625f32 * s1)
    let mut x1 = base + damping * (s1 + 0.0625f32 * s2)
    let mut x2 = base + damping * (s2 + 0.0625f32 * s3)
    let mut x3 = base + damping * (s3 + 0.0625f32 * s0)
    for hop in 0..8 {
      let norm = 1.0f32 / (1.0f32 + x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3)
      let nx0 = base + damping * (x0 * (1.0f32 - 0.05f32 * norm) + 0.0625f32 * x1)
      let nx1 = base + damping * (x1 * (1.0f32 - 0.05f32 * norm) + 0.0625f32 * x2)
      let nx2 = base + damping * (x2 * (1.0f32 - 0.05f32 * norm) + 0.0625f32 * x3)
      let nx3 = base + damping * (x3 * (1.0f32 - 0.05f32 * norm) + 0.0625f32 * x0)
      x0 = nx0
      x1 = nx1
      x2 = nx2
      x3 = nx3
      let _h = hop
    }
    next0[u] = x0
    next1[u] = x1
    next2[u] = x2
    next3[u] = x3
  }
}

pub fn pagerank_l1_swap(r0: &mut [f32], r1: &mut [f32], r2: &mut [f32], r3: &mut [f32], out_deg: &[f32], c0: &mut [f32], c1: &mut [f32], c2: &mut [f32], c3: &mut [f32], n0: &[f32], n1: &[f32], n2: &[f32], n3: &[f32], n: usize) -> f64
  requires r0.len == n && r1.len == n && r2.len == n && r3.len == n && out_deg.len == n && c0.len == n && c1.len == n && c2.len == n && c3.len == n && n0.len == n && n1.len == n && n2.len == n && n3.len == n
{
  par reduce(+, 0.0) for u in 0..n {
    let d = abs((n0[u] - r0[u]) as f64) + abs((n1[u] - r1[u]) as f64) + abs((n2[u] - r2[u]) as f64) + abs((n3[u] - r3[u]) as f64)
    let inv_d = 1.0f32 / out_deg[u]
    r0[u] = n0[u]
    r1[u] = n1[u]
    r2[u] = n2[u]
    r3[u] = n3[u]
    c0[u] = n0[u] * inv_d
    c1[u] = n1[u] * inv_d
    c2[u] = n2[u] * inv_d
    c3[u] = n3[u] * inv_d
    d
  }
}

pub fn escape_probe(n: usize) -> &f32 {
  region tmp {
    let buf = alloc<f32>(n) in tmp
    &buf[0]
  }
}

pub fn main() {
  region g {
    let n: usize = 16384
    let deg: usize = 64
    let m: usize = n * deg
    let row_ptr = alloc<usize>(n + 1usize) in g
    let col_idx = alloc<usize>(m) in g
    let edge_w = alloc<f32>(m) in g
    let out_deg = alloc<f32>(n) in g
    let r0 = alloc<f32>(n) in g
    let r1 = alloc<f32>(n) in g
    let r2 = alloc<f32>(n) in g
    let r3 = alloc<f32>(n) in g
    let c0 = alloc<f32>(n) in g
    let c1 = alloc<f32>(n) in g
    let c2 = alloc<f32>(n) in g
    let c3 = alloc<f32>(n) in g
    let n0 = alloc<f32>(n) in g
    let n1 = alloc<f32>(n) in g
    let n2 = alloc<f32>(n) in g
    let n3 = alloc<f32>(n) in g
    let init_r = 1.0f32 / n as f32
    let init_c = init_r / deg as f32
    for u in 0..n {
      row_ptr[u] = u * deg
      out_deg[u] = deg as f32
      r0[u] = init_r
      r1[u] = init_r * 0.5f32
      r2[u] = init_r * 0.25f32
      r3[u] = init_r * 0.125f32
      c0[u] = init_c
      c1[u] = init_c * 0.5f32
      c2[u] = init_c * 0.25f32
      c3[u] = init_c * 0.125f32
      for k in 0..deg {
        let e = u * deg + k
        col_idx[e] = (u + k * 7919usize + 1usize) % n
        edge_w[e] = 0.875f32 + (k % 4usize) as f32 * 0.0625f32
      }
    }
    row_ptr[n] = m
    let mut l1 = 0.0
    for iter in 0..96 {
      csr_pagerank_pull(row_ptr, col_idx, edge_w, c0, c1, c2, c3, n0, n1, n2, n3, n, 0.85f32)
      l1 += pagerank_l1_swap(r0, r1, r2, r3, out_deg, c0, c1, c2, c3, n0, n1, n2, n3, n) * (1.0 + iter as f64 * 0.001)
    }
    print_f64(l1)
  }
}
