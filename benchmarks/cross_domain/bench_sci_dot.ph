pub fn dot(a: &[f64], b: &[f64]) -> f64
  requires a.len == b.len
{
  par reduce(+, 0.0) for i in 0..a.len {
    a[i] * b[i]
  }
}

pub fn main() {
  region r {
    let n: usize = 16000000
    let a = alloc<f64>(n) in r
    let b = alloc<f64>(n) in r
    for i in 0..n {
      a[i] = ((i % 97) as f64) * 0.01
      b[i] = ((i % 89) as f64) * 0.01
    }
    let s = dot(a, b)
    print_i64(s as i64)
  }
}
