fn solve(x: f64, y: f64) -> f64 {
  let mut r = 0.0f64
  region rd {
    let mut buf = alloc<f64>(4) in rd
    for i in 0usize..4usize {
      buf[i] = x * y
      r += buf[i]
    }
  }
  r
}

fn main() -> i32 {
  let r1 = solve(2.0f64, 3.0f64)
  if r1 < 23.9f64 || r1 > 24.1f64 {
    return 1i32
  }
  let r2 = solve(1.5f64, 4.0f64)
  if r2 < 23.9f64 || r2 > 24.1f64 {
    return 1i32
  }
  0i32
}
