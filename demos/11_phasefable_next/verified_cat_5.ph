fn solve(x: i64, y: i64) -> i64 {
  let mut a = x
  let mut b = y
  while b != 0i64 {
    let t = a % b
    a = b
    b = t
  }
  a + 0i64
}

fn main() -> i32 {
  if solve(48i64, 18i64) != 6i64 {
    return 1i32
  }
  if solve(100i64, 35i64) != 5i64 {
    return 1i32
  }
  if solve(17i64, 13i64) != 1i64 {
    return 1i32
  }
  0i32
}
