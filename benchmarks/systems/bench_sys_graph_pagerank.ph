#simd
#tile(64)
pub fn build_csr(
  row_ptr: &mut [usize],
  col_idx: &mut [usize]
)
  requires row_ptr.len == 65537 && col_idx.len == 786432
{
  for v in 0usize..65536usize {
    let base: usize = v * 12usize
    row_ptr[v] = base
    for k in 0usize..12usize {
      let idx: usize = base + k
      let src: usize = (v * 2654435761usize + k * 40503usize) & 65535usize
      col_idx[idx] = src
    }
  }
  row_ptr[65536usize] = 786432usize
}

#simd
#tile(64)
pub fn pagerank_step(
  rank: &[f64],
  next_rank: &mut [f64],
  row_ptr: &[usize],
  col_idx: &[usize]
)
  requires rank.len == 65536 && next_rank.len == 65536 && row_ptr.len == 65537 && col_idx.len == 786432
{
  let damp: f64 = 0.85
  let base: f64 = 0.15 / 65536.0
  let inv_deg: f64 = 1.0 / 12.0

  par for v in 0usize..65536usize {
    let start: usize = row_ptr[v]
    let end: usize = row_ptr[v + 1usize]
    let mut sum: f64 = 0.0
    if end <= 786432usize {
      for e in start..end {
        let u: usize = col_idx[e]
        if u < 65536usize {
          sum = sum + rank[u] * inv_deg
        }
      }
    }
    next_rank[v] = base + damp * sum
  }
}

pub fn main() {
  region r {
    let n_verts: usize = 65536
    let n_edges: usize = 786432
    let n_iters: usize = 30

    let row_ptr = alloc<usize>(65537usize) in r
    let col_idx = alloc<usize>(n_edges) in r
    let rank = alloc<f64>(n_verts) in r
    let next_rank = alloc<f64>(n_verts) in r

    build_csr(row_ptr, col_idx)

    for v in 0usize..n_verts {
      let r0: f64 = (1.0 + ((v % 31usize) as f64) * 0.125) / 65536.0
      rank[v] = r0
      next_rank[v] = r0
    }

    for iter in 0usize..n_iters {
      if (iter % 2usize) == 0usize {
        pagerank_step(rank, next_rank, row_ptr, col_idx)
      } else {
        pagerank_step(next_rank, rank, row_ptr, col_idx)
      }
    }

    let mut checksum: f64 = 0.0
    for v in 0usize..n_verts {
      let w: f64 = ((v % 97usize) + 1usize) as f64
      checksum = checksum + rank[v] * w * 1000000.0
    }
    print_i64(checksum as i64)
  }
}
