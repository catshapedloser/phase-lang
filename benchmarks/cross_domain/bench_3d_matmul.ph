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

pub fn main() {
  region r {
    let n: usize = 384
    let a = alloc<f32>(n * n) in r
    let b = alloc<f32>(n * n) in r
    let c = alloc<f32>(n * n) in r
    for i in 0..(n * n) {
      a[i] = ((i % 17) as f32) * 0.0625f32
      b[i] = ((i % 13) as f32) * 0.0625f32
      c[i] = 0.0f32
    }
    matmul(a, b, c, n, n, n)
    let mut sum = 0.0
    for i in 0..(n * n) {
      sum += c[i] as f64
    }
    print_i64(sum as i64)
  }
}
