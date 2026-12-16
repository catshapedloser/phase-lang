use std::collections::VecI64;

pub fn main() -> i32 {
  let mut a = VecI64::new()
  a.push(41)
  let mut b = a
  b.push(1)
  b.free()
  a.push(7)
  print_i64(a.get(0usize))
  0i32
}
