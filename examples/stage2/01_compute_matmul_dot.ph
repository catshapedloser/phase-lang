pub fn dot(a: &[f64], b: &[f64]) -> f64
  requires a.len == b.len
{
  par reduce(+, 0.0) for i in 0..a.len {
    a[i] * b[i]
  }
}

pub fn norm2(a: &[f64]) -> f64 {
  dot(a, a)
}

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
    let m: usize = 3
    let k: usize = 2
    let n: usize = 3
    let a = alloc<f32>(m * k) in r
    let b = alloc<f32>(k * n) in r
    let c = alloc<f32>(m * n) in r

    // A = [[1, 2], [3, 4], [5, 6]]
    a[0] = 1.0f32; a[1] = 2.0f32
    a[2] = 3.0f32; a[3] = 4.0f32
    a[4] = 5.0f32; a[5] = 6.0f32

    // B = [[7, 8, 9], [10, 11, 12]]
    b[0] = 7.0f32; b[1] = 8.0f32; b[2] = 9.0f32
    b[3] = 10.0f32; b[4] = 11.0f32; b[5] = 12.0f32

    matmul(a, b, c, m, n, k)
    // Expected C = [[27, 30, 33], [61, 68, 75], [95, 106, 117]]
    assert c[0] == 27.0f32
    assert c[4] == 68.0f32
    assert c[8] == 117.0f32

    let mut c_sum = 0.0f64
    for idx in 0..c.len {
      c_sum += c[idx] as f64
    }
    assert c_sum == 612.0

    // Test dot & norm2 (shared slice aliasing without UB!)
    let v = alloc<f64>(4) in r
    v[0] = 1.5; v[1] = 2.5; v[2] = 3.5; v[3] = 4.5
    let n2 = norm2(v)
    assert n2 == 41.0

    print_f64(c_sum)
    print_f64(n2)
  }
}
