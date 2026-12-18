#simd
#unroll(4)
pub fn bitnet_ffn_layer(x: &mut [f64], x_norm: &mut [f64], hidden: &mut [f64], gamma: &[f64], w_gate: &[i8], w_up: &[i8], w_down: &[i8], scale_up: f64, scale_down: f64)
  requires x.len == 65536 && x_norm.len == 65536 && hidden.len == 131072 && gamma.len == 128 && w_gate.len == 32768 && w_up.len == 32768 && w_down.len == 32768
{
  let inv_d_model = 1.0 / 128.0
  par for t in 0usize..512usize {
    let mut ss = 0.0
    for j in 0usize..128usize {
      let v = x[t * 128usize + j]
      ss += v * v
    }
    let inv_rms = 1.0 / sqrt(ss * inv_d_model + 0.00001)
    for j in 0usize..128usize {
      x_norm[t * 128usize + j] = x[t * 128usize + j] * inv_rms * gamma[j]
    }
    for o in 0usize..256usize {
      let mut acc_g = 0.0
      let mut acc_u = 0.0
      for k in 0usize..128usize {
        let xk = x_norm[t * 128usize + k]
        acc_g += xk * (w_gate[o * 128usize + k] as f64)
        acc_u += xk * (w_up[o * 128usize + k] as f64)
      }
      let g = acc_g * scale_up
      let u = acc_u * scale_up
      let silu_g = g / (1.0 + exp(-g))
      hidden[t * 256usize + o] = silu_g * u
    }
    for j in 0usize..128usize {
      let mut acc_d = 0.0
      for o in 0usize..256usize {
        acc_d += hidden[t * 256usize + o] * (w_down[j * 256usize + o] as f64)
      }
      x[t * 128usize + j] = x[t * 128usize + j] + acc_d * scale_down
    }
  }
}

pub fn main() {
  region r {
    let t_count: usize = 512
    let d_model: usize = 128
    let d_ff: usize = 256
    let n_layers: usize = 2

    let x = alloc<f64>(t_count * d_model) in r
    let x_norm = alloc<f64>(t_count * d_model) in r
    let hidden = alloc<f64>(t_count * d_ff) in r
    let gamma = alloc<f64>(d_model) in r
    let w_gate = alloc<i8>(d_ff * d_model) in r
    let w_up = alloc<i8>(d_ff * d_model) in r
    let w_down = alloc<i8>(d_model * d_ff) in r

    for i in 0..(t_count * d_model) {
      x[i] = (((i * 17usize + 13usize) % 251usize) as f64 - 125.0) * 0.008
      x_norm[i] = 0.0
    }
    for i in 0..(t_count * d_ff) {
      hidden[i] = 0.0
    }
    for j in 0..d_model {
      gamma[j] = 0.85 + ((j % 31usize) as f64) * 0.01
    }
    for o in 0..d_ff {
      for k in 0..d_model {
        let vg = (o * 31usize + k * 17usize + (o % 7usize) * (k % 5usize) + 1usize) % 3usize
        let vu = (o * 23usize + k * 29usize + (o % 11usize) * (k % 7usize) + 2usize) % 3usize
        w_gate[o * d_model + k] = (vg as i8) - 1i8
        w_up[o * d_model + k] = (vu as i8) - 1i8
      }
    }
    for j in 0..d_model {
      for o in 0..d_ff {
        let vd = (j * 19usize + o * 37usize + (j % 13usize) * (o % 5usize)) % 3usize
        w_down[j * d_ff + o] = (vd as i8) - 1i8
      }
    }

    let scale_up = 1.0 / sqrt(d_model as f64)
    let scale_down = 1.0 / sqrt(d_ff as f64)

    for layer in 0..n_layers {
      let _l = layer
      bitnet_ffn_layer(x, x_norm, hidden, gamma, w_gate, w_up, w_down, scale_up, scale_down)
    }

    let mut sum = 0.0
    for i in 0..(t_count * d_model) {
      sum += x[i] * (1.0 + ((i % 7usize) as f64) * 0.125)
    }
    print_i64((sum * 1000.0) as i64)
  }
}
