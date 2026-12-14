#gpu
#tile(64, 64)
pub fn matmul(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize)
  requires a.len == m * k && b.len == k * n && c.len == m * n
{
  par for i in 0..m {
    for j in 0..n {
      let mut acc = 0.0f32
      for p in 0..k {
        acc += a[i * k + p] * b[p * n + j]
      }
      c[i * n + j] = acc
    }
  }
}
