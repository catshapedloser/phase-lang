fn walk(a: &[i64], i: usize, depth: i64) -> i64 {
  if depth == 0 { return a[i] }
  walk(a, i + 7usize, depth - 1)
}

pub fn main() -> i32 {
  region r {
    let x = alloc<i64>(8) in r
    for i in 0usize..8usize { x[i] = 3 }
    let d: i64 = cli_arg_count() as i64
    print_i64(walk(x, 1usize, d))
  }
  0i32
}
