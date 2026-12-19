fn collatz_steps(n: i64) -> i64 {
  let cur: i64 = n
  let steps: i64 = 0
  while cur > 1 {
    if cur % 2 == 0 {
      cur = cur / 2
    } else {
      cur = 3 * cur + 1
    }
    steps = steps + 1
  }
  return steps
}

fn main() -> i64 {
  return collatz_steps(27)
}
