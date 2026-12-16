fn sum_all(a: &[i64]) -> i64 {
  let mut acc: i64 = 0
  for i in 0usize..a.len {
    acc = acc + a[i]
  }
  acc
}

fn pick(a: &[i64], i: usize) -> i64 {
  if i < a.len { a[i] } else { 0 }
}

fn pick2(a: &[i64], i: usize) -> i64 {
  let j = i
  if j >= a.len { return 0 }
  a[j]
}

fn mid(a: &[i64]) -> i64 {
  if a.len == 0usize { return 0 }
  a[a.len / 2usize]
}

fn last(a: &[i64]) -> i64 {
  if a.len == 0usize { return 0 }
  a[a.len - 1usize]
}

fn stride(a: &[i64]) -> i64 {
  let mut acc: i64 = 0
  let mut i: usize = 0
  while i + 1usize < a.len {
    acc = wrapping_add(acc, a[i] ^ a[i + 1usize])
    i = i + 2usize
  }
  acc
}

fn raw(a: &[i64], i: usize) -> i64 {
  a[i]
}

pub fn main() -> i32 {
  region r {
    let x = alloc<i64>(8) in r
    for i in 0usize..8usize { x[i] = 3 }
    print_i64(sum_all(x) + pick(x, 2usize) + pick2(x, 3usize) + mid(x) + last(x) + stride(x) + raw(x, 1usize))
  }
  0i32
}
