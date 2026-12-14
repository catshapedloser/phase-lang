fn solve(x: i64, y: i64) -> i64 {
  let mut a = 0i64
  let mut b = 1i64
  let mut i = 0i64
  while i < x {
    let t = a + b
    a = b
    b = t
    i += 1i64
  }
  a + y
}

fn main() -> i32 {
  if solve(10i64, 0i64) != 55i64 {
    return 1i32
  }
  if solve(7i64, 5i64) != 18i64 {
    return 1i32
  }
  0i32
}
