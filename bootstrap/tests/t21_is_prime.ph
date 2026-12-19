fn is_prime(n: i64) -> i64 {
  if n < 2 {
    return 0
  }
  let d: i64 = 2
  while d * d <= n {
    if n % d == 0 {
      return 0
    }
    d = d + 1
  }
  return 1
}

fn main() -> i64 {
  let k: i64 = 2
  let count: i64 = 0
  while k <= 50 {
    count = count + is_prime(k)
    k = k + 1
  }
  return count
}
