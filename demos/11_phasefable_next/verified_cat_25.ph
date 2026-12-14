fn solve(x: f64, y: f64) -> f64 {
  let mut a = x - y
  if a > 1.0f64 {
    a = 1.0f64
  }
  if a < 0.0f64 - 1.0f64 {
    a = 0.0f64 - 1.0f64
  }
  sin(2.0f64 * a) * 2.0f64
}

fn main() -> i32 {
  let r0 = solve(1.0f64, 1.0f64)
  if r0 < -0.01f64 || r0 > 0.01f64 {
    return 1i32
  }
  let r1 = solve(2.0f64, 0.5f64)
  if r1 < 1.80f64 || r1 > 1.83f64 {
    return 1i32
  }
  0i32
}
