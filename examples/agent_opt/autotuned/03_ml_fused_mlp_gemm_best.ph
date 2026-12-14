#gpu
#schedule("metal_gpu")
#tile(64, 64)
#fuse(3)
#assume_contracts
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
    for i in 0..m * k {
      a[i] = (i % 17usize) as f32 * 0.015625f32 - 0.1f32
    }
    for i in 0..k * n {
      b[i] = (i % 13usize) as f32 * 0.015625f32 - 0.08f32
    }
    for j in 0..n {
      bias[j] = (j % 7usize) as f32 * 0.0625f32
    }
    let mut loss_sum = 0.0
    for step in 0..12 {
      mlp_gemm_bias_relu(a, b, bias, c, m, n, k)
      loss_sum += mlp_loss_reduce(c, m * n) * (0.00001 + step as f64 * 0.000001)
    }
    print_f64(loss_sum)
  }
}
