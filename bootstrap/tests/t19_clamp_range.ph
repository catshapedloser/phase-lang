fn clamp_val(x: i64, lo: i64, hi: i64) -> i64 {
  if x < lo {
    return lo
  }
  if x > hi {
    return hi
  }
  return x
}

fn main() -> i64 {
  let a: i64 = clamp_val(5, 10, 42)
  let b: i64 = clamp_val(99, 10, 42)
  return b - a + 10
}
