fn solve(x: u64, y: u64) -> u64 {
  let mut a = x ^ x << 13u64
  a = a ^ a >> 17u64
  a = a ^ a << 31u64
  (a + y) * 16777619u64
}

fn main() -> i32 {
  let r1 = solve(1234567u64, 7u64)
  let r2 = solve(1234568u64, 7u64)
  if r1 == r2 || r1 == 0u64 {
    return 1i32
  }
  0i32
}
