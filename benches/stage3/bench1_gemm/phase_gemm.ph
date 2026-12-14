#tile(32, 32)
pub fn gemm_bias_relu(
  a: &[f32], b: &[f32], bias: &[f32], c: &mut [f32],
  m: usize, n: usize, k: usize
)
  requires a.len == m * k && b.len == k * n && bias.len == n && c.len == m * n
{
  par for i in 0..m {
    for j in 0..n {
      let mut acc = 0.0f32
      for p in 0..k {
        acc += a[i * k + p] * b[p * n + j]
      }
      let z = acc + bias[j]
      c[i * n + j] = if z > 0.0f32 { z } else { 0.0f32 }
    }
  }
}

pub fn main() {
  region r {
    let m: usize = 1024
    let n: usize = 1024
    let k: usize = 1024
    let a = alloc<f32>(m * k) in r
    let b = alloc<f32>(k * n) in r
    let bias = alloc<f32>(n) in r
    let c = alloc<f32>(m * n) in r

    for i in 0..(m * k) {
      a[i] = ((i % 17) as f32) * 0.03125f32 - 0.25f32
    }
    for i in 0..(k * n) {
      b[i] = ((i % 13) as f32) * 0.03125f32 - 0.1875f32
    }
    for j in 0..n {
      bias[j] = ((j % 9) as f32) * 0.125f32 - 0.5f32
    }

    // 3 warmup runs
    for _w in 0..3 {
      gemm_bias_relu(a, b, bias, c, m, n, k)
    }

    // 25 steady-state measured runs (>= 50ms total)
    let iters: usize = 25
    let t0 = now_ns()
    for _it in 0..iters {
      gemm_bias_relu(a, b, bias, c, m, n, k)
    }
    let t1 = now_ns()

    // Checksum for parity verification
    let mut chk = 0.0
    for idx in 0..(m * n) {
      if idx % 997usize == 0usize {
        chk += c[idx] as f64
      }
    }
    let per_iter_ms = ((t1 - t0) as f64) / 1000000.0 / (iters as f64)
    print_f64(per_iter_ms)
    print_f64(chk)
  }
}
