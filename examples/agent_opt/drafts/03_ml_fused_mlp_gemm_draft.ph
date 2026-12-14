pub fn mlp_gemm_bias_relu(a: &[f32], b: &[f32], bias: &[f32], c: &mut [f32], m: usize, n: usize, k: usize)
  requires a.len == m * k && b.len == k * n && bias.len == n && c.len == m * n
{
  par for i in 0..m {
    for j in 0..n {
      let mut acc = 0.0f32
      for p in 0..k {
        acc += a[i * k + p] * b[p * n + j]
      }
      let z = acc + bias[j]
      c[i * n + j] = if z > 0.0f32 {
        z
      } else {
        0.0f32
      }
    }
  }
}

pub fn mlp_loss_reduce(c: &[f32], n_elems: usize) -> f64
  requires c.len == n_elems
{
  par reduce(+, 0.0) for idx in 0..n_elems {
    c[idx] as f64
  }
}

#gpu
pub fn main() {
  region r {
    let m: usize = 2048
    let n: usize = 2048
    let k: usize = 2048
    let a = alloc<f32>(m * k) in r
    let b = alloc<f32>(k * n) in r
    let bias = alloc<f32>(n) in r
    let c = alloc<f32>(m * n) in r
    let c_alias = &mut c
    let c_ro = &c
    let _ = c_alias
    let _ = c_ro
    print_f64(0.0)
  }
}
