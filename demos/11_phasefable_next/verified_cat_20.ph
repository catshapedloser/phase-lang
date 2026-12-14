fn solve(x: f64, y: f64) -> f64 {
  let mut a = x
  if a < 0.0f64 {
    a = 0.0f64 - x
  }
  if a < 0.5f64 {
    0.0f64
  } else if x > 0.0f64 {
    y
  } else {
    0.0f64 - y
  }
}

fn main() -> i32 {
  if solve(0.2f64, 2.0f64) != 0.0f64 {
    return 1i32
  }
  if solve(1.5f64, 2.0f64) != 2.0f64 {
    return 1i32
  }
  if solve(-1.5f64, 2.0f64) != -2.0f64 {
    return 1i32
  }
  0i32
}
