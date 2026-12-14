fn solve(x: u64, y: u64) -> u64 {
  let mut a = 2166136261u64
  let mut i = 0u64
  while i < 13u64 {
    a = (a ^ x + i) * 16777619u64
    i += 1u64
  }
  a ^ y
}

fn main() -> i32 {
  let h1 = solve(42u64, 99u64)
  let h2 = solve(43u64, 99u64)
  if h1 == h2 || h1 == 0u64 {
    return 1i32
  }
  0i32
}
