#simd
#tile(64)
pub fn qkv_proj_phase(
  x: &[f64],
  x_norm: &mut [f64],
  q: &mut [f64],
  k: &mut [f64],
  v: &mut [f64],
  w_norm_attn: &[f64],
  wq: &[f64],
  wk: &[f64],
  wv: &[f64]
)
  requires x.len == 32768 && x_norm.len == 32768 && q.len == 32768 && k.len == 32768 && v.len == 32768 && w_norm_attn.len == 256 && wq.len == 65536 && wk.len == 65536 && wv.len == 65536
{
  let inv_d_model = 1.0 / 256.0
  par for t in 0usize..128usize {
    let t_off = t * 256usize
    let mut ss = 0.0
    for j in 0usize..256usize {
      let xv = x[t_off + j]
      ss += xv * xv
    }
    let inv_rms = 1.0 / sqrt(ss * inv_d_model + 0.00001)
    for j in 0usize..256usize {
      x_norm[t_off + j] = x[t_off + j] * inv_rms * w_norm_attn[j]
    }
    for o in 0usize..256usize {
      let w_off = o * 256usize
      let mut acc_q = 0.0
      let mut acc_k = 0.0
      let mut acc_v = 0.0
      for j in 0usize..256usize {
        let xj = x_norm[t_off + j]
        acc_q += xj * wq[w_off + j]
        acc_k += xj * wk[w_off + j]
        acc_v += xj * wv[w_off + j]
      }
      q[t_off + o] = acc_q
      k[t_off + o] = acc_k
      v[t_off + o] = acc_v
    }
  }
}

#simd
pub fn rope_phase(
  q: &mut [f64],
  k: &mut [f64],
  rope_cos: &[f64],
  rope_sin: &[f64]
)
  requires q.len == 32768 && k.len == 32768 && rope_cos.len == 2048 && rope_sin.len == 2048
{
  for t in 0usize..128usize {
    let t_off = t * 256usize
    let r_off = t * 16usize
    for h in 0usize..8usize {
      let base = t_off + h * 32usize
      for p in 0usize..16usize {
        let c = rope_cos[r_off + p]
        let s = rope_sin[r_off + p]
        let idx0 = base + p * 2usize
        let idx1 = idx0 + 1usize
        let q0 = q[idx0]
        let q1 = q[idx1]
        q[idx0] = q0 * c - q1 * s
        q[idx1] = q0 * s + q1 * c
        let k0 = k[idx0]
        let k1 = k[idx1]
        k[idx0] = k0 * c - k1 * s
        k[idx1] = k0 * s + k1 * c
      }
    }
  }
}

#simd
#tile(64)
pub fn attention_phase(
  q: &[f64],
  k: &[f64],
  v: &[f64],
  attn_out: &mut [f64],
  scale_attn: f64
)
  requires q.len == 32768 && k.len == 32768 && v.len == 32768 && attn_out.len == 32768
{
  par for th in 0usize..1024usize {
    let t = th / 8usize
    let h = th % 8usize
    let h_off = h * 32usize
    let out_base = th * 32usize
    let q_base = t * 256usize + h_off
    for d in 0usize..32usize {
      attn_out[out_base + d] = 0.0
    }
    let mut m = -1.0e30
    let mut l = 0.0
    let s_end = t + 1usize
    for s in 0usize..s_end {
      let k_base = s * 256usize + h_off
      let mut dot = 0.0
      for d in 0usize..32usize {
        dot += q[q_base + d] * k[k_base + d]
      }
      let score = dot * scale_attn
      if score > m {
        let alpha = exp(m - score)
        l = l * alpha + 1.0
        for d in 0usize..32usize {
          attn_out[out_base + d] = attn_out[out_base + d] * alpha + v[k_base + d]
        }
        m = score
      } else {
        let w = exp(score - m)
        l = l + w
        for d in 0usize..32usize {
          attn_out[out_base + d] = attn_out[out_base + d] + w * v[k_base + d]
        }
      }
    }
    let inv_l = 1.0 / l
    for d in 0usize..32usize {
      attn_out[out_base + d] = attn_out[out_base + d] * inv_l
    }
  }
}

#simd
#tile(64)
pub fn out_proj_ffn_phase(
  x: &mut [f64],
  x_norm: &mut [f64],
  attn_out: &[f64],
  hidden: &mut [f64],
  wo: &[f64],
  w_norm_ffn: &[f64],
  w_gate: &[f64],
  w_up: &[f64],
  w_down: &[f64]
)
  requires x.len == 32768 && x_norm.len == 32768 && attn_out.len == 32768 && hidden.len == 65536 && wo.len == 65536 && w_norm_ffn.len == 256 && w_gate.len == 131072 && w_up.len == 131072 && w_down.len == 131072
{
  let inv_d_model = 1.0 / 256.0
  par for t in 0usize..128usize {
    let t_off = t * 256usize
    let h_off = t * 512usize
    for o in 0usize..256usize {
      let w_off = o * 256usize
      let mut acc_o = 0.0
      for j in 0usize..256usize {
        acc_o += attn_out[t_off + j] * wo[w_off + j]
      }
      x[t_off + o] = x[t_off + o] + acc_o
    }
    let mut ss = 0.0
    for j in 0usize..256usize {
      let xv = x[t_off + j]
      ss += xv * xv
    }
    let inv_rms = 1.0 / sqrt(ss * inv_d_model + 0.00001)
    for j in 0usize..256usize {
      x_norm[t_off + j] = x[t_off + j] * inv_rms * w_norm_ffn[j]
    }
    for o in 0usize..512usize {
      let w_off = o * 256usize
      let mut acc_g = 0.0
      let mut acc_u = 0.0
      for j in 0usize..256usize {
        let xj = x_norm[t_off + j]
        acc_g += xj * w_gate[w_off + j]
        acc_u += xj * w_up[w_off + j]
      }
      let silu_g = acc_g / (1.0 + exp(-acc_g))
      hidden[h_off + o] = silu_g * acc_u
    }
    for o in 0usize..256usize {
      let w_off = o * 512usize
      let mut acc_d = 0.0
      for j in 0usize..512usize {
        acc_d += hidden[h_off + j] * w_down[w_off + j]
      }
      x[t_off + o] = x[t_off + o] + acc_d
    }
  }
}

pub fn main() {
  region r {
    let seq: usize = 128
    let d_model: usize = 256
    let d_ff: usize = 512
    let half_dim: usize = 16
    let n_layers: usize = 2

    let x = alloc<f64>(seq * d_model) in r
    let x_norm = alloc<f64>(seq * d_model) in r
    let q = alloc<f64>(seq * d_model) in r
    let k = alloc<f64>(seq * d_model) in r
    let v = alloc<f64>(seq * d_model) in r
    let attn_out = alloc<f64>(seq * d_model) in r
    let hidden = alloc<f64>(seq * d_ff) in r

    let w_norm_attn = alloc<f64>(d_model) in r
    let w_norm_ffn = alloc<f64>(d_model) in r
    let wq = alloc<f64>(d_model * d_model) in r
    let wk = alloc<f64>(d_model * d_model) in r
    let wv = alloc<f64>(d_model * d_model) in r
    let wo = alloc<f64>(d_model * d_model) in r
    let w_gate = alloc<f64>(d_ff * d_model) in r
    let w_up = alloc<f64>(d_ff * d_model) in r
    let w_down = alloc<f64>(d_model * d_ff) in r
    let rope_cos = alloc<f64>(seq * half_dim) in r
    let rope_sin = alloc<f64>(seq * half_dim) in r

    for i in 0usize..(seq * d_model) {
      x[i] = (((i * 17usize + 13usize) % 251usize) as f64 - 125.0) * 0.008
      x_norm[i] = 0.0
      q[i] = 0.0
      k[i] = 0.0
      v[i] = 0.0
      attn_out[i] = 0.0
    }
    for i in 0usize..(seq * d_ff) {
      hidden[i] = 0.0
    }
    for d in 0usize..d_model {
      w_norm_attn[d] = 0.9 + ((d % 23usize) as f64) * 0.01
      w_norm_ffn[d] = 0.85 + ((d % 29usize) as f64) * 0.01
    }
    for o in 0usize..d_model {
      for j in 0usize..d_model {
        let idx = o * d_model + j
        wq[idx] = (((o * 13usize + j * 7usize + 3usize) % 31usize) as f64 - 15.0) * 0.004
        wk[idx] = (((o * 11usize + j * 19usize + 5usize) % 31usize) as f64 - 15.0) * 0.004
        wv[idx] = (((o * 23usize + j * 5usize + 7usize) % 31usize) as f64 - 15.0) * 0.004
        wo[idx] = (((o * 29usize + j * 17usize + 11usize) % 31usize) as f64 - 15.0) * 0.004
      }
    }
    for o in 0usize..d_ff {
      for j in 0usize..d_model {
        let idx = o * d_model + j
        w_gate[idx] = (((o * 31usize + j * 13usize + 1usize) % 31usize) as f64 - 15.0) * 0.004
        w_up[idx] = (((o * 17usize + j * 29usize + 2usize) % 31usize) as f64 - 15.0) * 0.004
      }
    }
    for o in 0usize..d_model {
      for j in 0usize..d_ff {
        let idx = o * d_ff + j
        w_down[idx] = (((o * 19usize + j * 37usize + 4usize) % 31usize) as f64 - 15.0) * 0.0028
      }
    }
    for t in 0usize..seq {
      for p in 0usize..half_dim {
        let freq = exp(-((2.0 * (p as f64)) / 32.0) * 9.210340371976184)
        let angle = (t as f64) * freq
        rope_cos[t * half_dim + p] = cos(angle)
        rope_sin[t * half_dim + p] = sin(angle)
      }
    }

    let scale_attn = 1.0 / sqrt(32.0)

    for layer in 0usize..n_layers {
      let _l = layer
      qkv_proj_phase(x, x_norm, q, k, v, w_norm_attn, wq, wk, wv)
      rope_phase(q, k, rope_cos, rope_sin)
      attention_phase(q, k, v, attn_out, scale_attn)
      out_proj_ffn_phase(x, x_norm, attn_out, hidden, wo, w_norm_ffn, w_gate, w_up, w_down)
    }

    let mut sum = 0.0
    for i in 0usize..(seq * d_model) {
      sum += x[i] * (1.0 + ((i % 7usize) as f64) * 0.125)
    }
    print_i64((sum * 1000.0) as i64)
  }
}
