fn solve(x: i64, y: i64) -> i64 {
  let mut lo = 0i64
  let mut hi = x
  while lo < hi {
    let mid = (lo + hi) / 2i64
    if mid * mid < y {
      lo = mid + 1i64
    } else {
      hi = mid
    }
  }
  lo
}

fn main() -> i32 {
  if solve(100i64, 50i64) != 8i64 {
    return 1i32
  }
  if solve(100i64, 81i64) != 9i64 {
    return 1i32
  }
  0i32
}
