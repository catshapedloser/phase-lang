#simd
#tile(64)
fn align_pair(
  q: &[u8],
  r: &[u8],
  dp: &mut [i64]
) -> i64
  requires q.len == 128 && r.len == 128 && dp.len == 258
{
  for j in 0usize..129usize {
    dp[j] = 0
    dp[129usize + j] = 0
  }

  let mut best: i64 = 0
  for i in 0usize..128usize {
    let qb = q[i]
    let prev_base = if (i & 1usize) == 0usize { 0usize } else { 129usize }
    let curr_base = if (i & 1usize) == 0usize { 129usize } else { 0usize }
    dp[curr_base] = 0
    let mut left: i64 = 0

    for j in 0usize..128usize {
      let rb = r[j]
      let sub: i64 = if qb == rb { 2 } else { -1 }
      let diag = dp[prev_base + j] + sub
      let up = dp[prev_base + j + 1usize] - 2
      let lf = left - 2

      let mut val: i64 = 0
      if diag > val { val = diag }
      if up > val { val = up }
      if lf > val { val = lf }

      dp[curr_base + j + 1usize] = val
      left = val
      if val > best { best = val }
    }
  }
  best
}

#simd
#tile(64)
pub fn smith_waterman_batch(
  queries: &[u8],
  refs: &[u8],
  dp_buf: &mut [i64],
  best_scores: &mut [i64]
)
  requires queries.len == 262144 && refs.len == 262144 && dp_buf.len == 528384 && best_scores.len == 2048
{
  par for p in 0usize..2048usize {
    let seq_base = p * 128usize
    let dp_base = p * 258usize
    best_scores[p] = align_pair(
      &queries[seq_base..seq_base + 128usize],
      &refs[seq_base..seq_base + 128usize],
      &mut dp_buf[dp_base..dp_base + 258usize]
    )
  }
}

pub fn main() {
  region r {
    let n_pairs: usize = 2048
    let seq_len: usize = 128
    let total_bases: usize = n_pairs * seq_len
    let dp_total: usize = n_pairs * 258usize

    let queries = alloc<u8>(total_bases) in r
    let refs = alloc<u8>(total_bases) in r
    let dp_buf = alloc<i64>(dp_total) in r
    let best_scores = alloc<i64>(n_pairs) in r

    let mut s: i64 = 305419896
    for i in 0usize..total_bases {
      s = (s * 1664525 + 1013904223) % 4294967296
      queries[i] = ((s >> 24) & 3) as u8
    }
    for i in 0usize..total_bases {
      s = (s * 1664525 + 1013904223) % 4294967296
      refs[i] = ((s >> 24) & 3) as u8
    }

    smith_waterman_batch(queries, refs, dp_buf, best_scores)

    let mut checksum: i64 = 0
    for p in 0usize..n_pairs {
      checksum = checksum + best_scores[p] * ((p + 1usize) as i64)
    }
    print_i64(checksum)
  }
}
