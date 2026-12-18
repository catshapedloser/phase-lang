// Multi-Head Causal Tiled Online-Softmax FlashAttention (8 heads x 512 seq_len x 64 head_dim, Bc=32)
// Zero-GC region arena, par for across attention queries, O(N) tiled online softmax, zero bounds traps in hot worker.

pub fn run_flash_attention(
  q: &[f32],
  k: &[f32],
  v: &[f32],
  out: &mut [f32],
  tile_scores: &mut [f32],
  n_heads: usize,
  seq_len: usize,
  head_dim: usize,
  bc: usize
)
  requires n_heads > 0 && seq_len > 0 && head_dim > 0 && bc > 0
{
  let total_rows = n_heads * seq_len
  let total_elems = total_rows * head_dim
  let total_scores = total_rows * bc
  if q.len < total_elems || k.len < total_elems || v.len < total_elems || out.len < total_elems || tile_scores.len < total_scores {
    return
  }
  let f_zero: f32 = 0.0 as f32
  let f_one: f32 = 1.0 as f32
  let neg_inf: f32 = -1000000000.0 as f32
  let inv_sqrt_d: f32 = f_one / (sqrt(head_dim as f64) as f32)

  for h in 0..n_heads {
    let head_row_base = h * seq_len
    par for qi in 0..seq_len {
      let q_row = head_row_base + qi
      if q_row < total_rows {
        let q_base = q_row * head_dim
        let ts_base = q_row * bc
        for d in 0..head_dim {
          out[q_base + d] = f_zero
        }
        let mut m_i: f32 = neg_inf
        let mut l_i: f32 = f_zero
        let causal_len = qi + 1
        let mut k_start: usize = 0
        while k_start < causal_len {
          let mut m_tile: f32 = neg_inf
          for t in 0..bc {
            let kj = k_start + t
            if kj < causal_len {
              let k_row = head_row_base + kj
              if k_row < total_rows {
                let k_base = k_row * head_dim
                let mut dot: f32 = f_zero
                for d in 0..head_dim {
                  dot += q[q_base + d] * k[k_base + d]
                }
                let s = dot * inv_sqrt_d
                tile_scores[ts_base + t] = s
                if s > m_tile {
                  m_tile = s
                }
              }
            }
          }
          let m_new = if m_tile > m_i { m_tile } else { m_i }
          if k_start > 0 {
            let alpha: f32 = exp((m_i - m_new) as f64) as f32
            for d in 0..head_dim {
              out[q_base + d] = out[q_base + d] * alpha
            }
            l_i = l_i * alpha
          }
          for t in 0..bc {
            let kj = k_start + t
            if kj < causal_len {
              let p: f32 = exp((tile_scores[ts_base + t] - m_new) as f64) as f32
              l_i += p
              let v_row = head_row_base + kj
              if v_row < total_rows {
                let v_base = v_row * head_dim
                for d in 0..head_dim {
                  out[q_base + d] = out[q_base + d] + p * v[v_base + d]
                }
              }
            }
          }
          m_i = m_new
          k_start += bc
        }
        let inv_l: f32 = f_one / l_i
        for d in 0..head_dim {
          out[q_base + d] = out[q_base + d] * inv_l
        }
      }
    }
  }
}

pub fn main() {
  region r {
    let n_heads: usize = 8
    let seq_len: usize = 512
    let head_dim: usize = 64
    let bc: usize = 32
    let total_rows: usize = n_heads * seq_len
    let total: usize = total_rows * head_dim
    let q = alloc<f32>(total) in r
    let k = alloc<f32>(total) in r
    let v = alloc<f32>(total) in r
    let out = alloc<f32>(total) in r
    let tile_scores = alloc<f32>(total_rows * bc) in r

    for i in 0..total {
      let mix1 = ((i * 37 + (i >> 5) * 17 + 13) & 255) as f32
      let mix2 = ((i * 53 + (i >> 6) * 29 + 7) & 255) as f32
      let mix3 = ((i * 19 + (i >> 4) * 11 + 23) & 127) as f32
      q[i] = (mix1 - (128.0 as f32)) * (0.015625 as f32)
      k[i] = (mix2 - (128.0 as f32)) * (0.015625 as f32)
      v[i] = (mix3 - (64.0 as f32)) * (0.03125 as f32)
      out[i] = 0.0 as f32
    }
    for i in 0..(total_rows * bc) {
      tile_scores[i] = 0.0 as f32
    }

    run_flash_attention(q, k, v, out, tile_scores, n_heads, seq_len, head_dim, bc)

    let mut acc: f64 = 0.0
    for i in 0..total {
      if (i & 31) == 0 {
        acc += out[i] as f64
      }
    }
    print_i64((acc * 1000.0) as i64)
  }
}
