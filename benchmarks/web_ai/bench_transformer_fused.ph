// Fused Transformer RMSNorm + SwiGLU-gate + Residual Block (seq_len=2048, d_model=1024, 16 layers)
// Tests hoisted 2D row-offset tensor indexing (let base = row * d_model; x[base + c]) inside par for.

pub fn run_transformer_fused(
  x: &[f32],
  gate: &[f32],
  up: &[f32],
  gamma: &[f32],
  out: &mut [f32],
  seq_len: usize,
  d_model: usize,
  layers: usize
)
  requires seq_len > 0 && d_model > 0 && gamma.len >= d_model
{
  let total = seq_len * d_model
  if x.len < total || gate.len < total || up.len < total || out.len < total {
    return
  }
  let f_one: f32 = 1.0 as f32
  let f_zero: f32 = 0.0 as f32
  let f_quarter: f32 = 0.25 as f32
  let f_eps: f32 = 0.00001 as f32
  let inv_d: f32 = f_one / (d_model as f32)
  for layer in 0..layers {
    let lscale: f32 = f_one + ((layer as f32) * (0.01 as f32))
    par for row in 0..seq_len {
      let base = row * d_model
      let mut ss: f32 = f_zero
      for c in 0..d_model {
        let v = x[base + c]
        ss += v * v
      }
      let inv_rms: f32 = f_one / (sqrt((ss * inv_d + f_eps) as f64) as f32)
      for c in 0..d_model {
        let xv = x[base + c]
        let xn = xv * inv_rms * gamma[c] * lscale
        let g = gate[base + c] + xn * f_quarter
        let ag = if g >= f_zero { g } else { -g }
        let silu_g = g / (f_one + ag)
        out[base + c] = xv + silu_g * up[base + c]
      }
    }
  }
}

pub fn main() {
  region r {
    let seq_len: usize = 2048
    let d_model: usize = 1024
    let total: usize = seq_len * d_model
    let x = alloc<f32>(total) in r
    let gate = alloc<f32>(total) in r
    let up = alloc<f32>(total) in r
    let gamma = alloc<f32>(d_model) in r
    let out = alloc<f32>(total) in r

    for c in 0..d_model {
      gamma[c] = (0.8 as f32) + ((c & 31) as f32) * (0.0125 as f32)
    }
    for i in 0..total {
      let k = (i & 255) as f32
      x[i] = (k - (128.0 as f32)) * (0.015625 as f32)
      gate[i] = (((i & 127) as f32) - (64.0 as f32)) * (0.015625 as f32)
      up[i] = (((i & 63) as f32) - (32.0 as f32)) * (0.03125 as f32)
      out[i] = 0.0 as f32
    }

    run_transformer_fused(x, gate, up, gamma, out, seq_len, d_model, 16)

    let mut acc: f64 = 0.0
    for i in 0..total {
      if (i & 63) == 0 {
        acc += out[i] as f64
      }
    }
    print_i64((acc * 1000.0) as i64)
  }
}
