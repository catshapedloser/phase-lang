fn solve(x: f64, y: f64) -> f64 {
  let mut a = 0.5f64 + 0.5f64 * (y - x)
  if a < 0.0f64 {
    a = 0.0f64
  }
  if a > 1.0f64 {
    a = 1.0f64
  }
  (1.0f64 - a) * y + a * x - 0.5f64 * a
}

fn main() -> i32 {
  let r1 = solve(1.0f64, 1.0f64)
  if r1 < 0.74f64 || r1 > 0.76f64 {
    return 1i32
  }
  let r2 = solve(0.0f64, 4.0f64)
  if r2 < -0.51f64 || r2 > -0.49f64 {
    return 1i32
  }
  0i32
}
