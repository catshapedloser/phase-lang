fn sum_sq(n: i64) -> i64 {
  let i: i64 = 1
  let acc: i64 = 0
  while i <= n {
    acc = acc + i * i
    i = i + 1
  }
  return acc
}

fn main() -> i64 {
  return sum_sq(10)
}
