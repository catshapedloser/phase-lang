fn solve(x: u64, y: u64) -> u64 {
  let mut t = x ^ y
  let mut c = 0u64
  while t != 0u64 {
    c += t & 1u64
    t = t >> 1u64
  }
  c + 0u64
}

fn main() -> i32 {
  if solve(15u64, 0u64) != 4u64 {
    return 1i32
  }
  if solve(255u64, 15u64) != 4u64 {
    return 1i32
  }
  if solve(0u64, 0u64) != 0u64 {
    return 1i32
  }
  0i32
}
