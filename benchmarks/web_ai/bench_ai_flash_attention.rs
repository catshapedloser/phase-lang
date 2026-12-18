fn run_flash_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    tile_scores: &mut [f32],
    n_heads: usize,
    seq_len: usize,
    head_dim: usize,
    bc: usize,
) {
    let inv_sqrt_d = 1.0f32 / ((head_dim as f64).sqrt() as f32);
    let neg_inf = -1_000_000_000.0f32;

    for h in 0..n_heads {
        let head_row_base = h * seq_len;
        for qi in 0..seq_len {
            let q_row = head_row_base + qi;
            let q_base = q_row * head_dim;
            let ts_base = q_row * bc;
            for d in 0..head_dim {
                out[q_base + d] = 0.0f32;
            }
            let mut m_i = neg_inf;
            let mut l_i = 0.0f32;
            let causal_len = qi + 1;
            let mut k_start = 0usize;
            while k_start < causal_len {
                let mut m_tile = neg_inf;
                for t in 0..bc {
                    let kj = k_start + t;
                    if kj < causal_len {
                        let k_base = (head_row_base + kj) * head_dim;
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += q[q_base + d] * k[k_base + d];
                        }
                        let s = dot * inv_sqrt_d;
                        tile_scores[ts_base + t] = s;
                        if s > m_tile {
                            m_tile = s;
                        }
                    }
                }
                let m_new = if m_tile > m_i { m_tile } else { m_i };
                if k_start > 0 {
                    let alpha = ((m_i - m_new) as f64).exp() as f32;
                    for d in 0..head_dim {
                        out[q_base + d] *= alpha;
                    }
                    l_i *= alpha;
                }
                for t in 0..bc {
                    let kj = k_start + t;
                    if kj < causal_len {
                        let p = ((tile_scores[ts_base + t] - m_new) as f64).exp() as f32;
                        l_i += p;
                        let v_base = (head_row_base + kj) * head_dim;
                        for d in 0..head_dim {
                            out[q_base + d] += p * v[v_base + d];
                        }
                    }
                }
                m_i = m_new;
                k_start += bc;
            }
            let inv_l = 1.0f32 / l_i;
            for d in 0..head_dim {
                out[q_base + d] *= inv_l;
            }
        }
    }
}

fn main() {
    let n_heads: usize = 8;
    let seq_len: usize = 512;
    let head_dim: usize = 64;
    let bc: usize = 32;
    let total_rows = n_heads * seq_len;
    let total = total_rows * head_dim;

    let mut q = vec![0.0f32; total];
    let mut k = vec![0.0f32; total];
    let mut v = vec![0.0f32; total];
    let mut out = vec![0.0f32; total];
    let mut tile_scores = vec![0.0f32; total_rows * bc];

    for i in 0..total {
        let mix1 = ((i.wrapping_mul(37).wrapping_add((i >> 5).wrapping_mul(17)).wrapping_add(13)) & 255) as f32;
        let mix2 = ((i.wrapping_mul(53).wrapping_add((i >> 6).wrapping_mul(29)).wrapping_add(7)) & 255) as f32;
        let mix3 = ((i.wrapping_mul(19).wrapping_add((i >> 4).wrapping_mul(11)).wrapping_add(23)) & 127) as f32;
        q[i] = (mix1 - 128.0f32) * 0.015625f32;
        k[i] = (mix2 - 128.0f32) * 0.015625f32;
        v[i] = (mix3 - 64.0f32) * 0.03125f32;
    }

    run_flash_attention(&q, &k, &v, &mut out, &mut tile_scores, n_heads, seq_len, head_dim, bc);

    let mut acc: f64 = 0.0;
    for i in 0..total {
        if (i & 31) == 0 {
            acc += out[i] as f64;
        }
    }
    println!("{}", (acc * 1000.0) as i64);
}
