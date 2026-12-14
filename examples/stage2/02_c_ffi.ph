#repr(C)
copy struct Pair {
  x: f64
  y: i64
}

#repr(C)
copy struct Hfa2 {
  a: f64
  b: f64
}

#repr(C)
copy struct Big3 {
  a: i64
  b: i64
  c: i64
}

extern "C" {
  fn c_add_scaled(a: i64, b: i64, scale: i64) -> i64;
  fn c_flip_bool(b: bool) -> bool;
  fn c_sum_ptr(p: *f64, n: usize) -> f64;
  fn c_scale_mut_ptr(p: *mut f64, n: usize, factor: f64);
  fn c_sum_slice(s: &[f64]) -> f64;
  fn c_transform_pair(p: Pair) -> Pair;
  fn c_transform_hfa2(h: Hfa2) -> Hfa2;
  fn c_transform_big3(b: Big3) -> Big3;
}

pub fn main() {
  let s = c_add_scaled(3, 4, 6)
  assert s == 42
  assert c_flip_bool(false) == true
  assert c_flip_bool(true) == false

  let p0 = Pair(3.5, 32)
  let p1 = c_transform_pair(p0)
  assert p1.x == 8.0
  assert p1.y == 42

  let h0 = Hfa2(10.0, 2.5)
  let h1 = c_transform_hfa2(h0)
  assert h1.a == 12.5
  assert h1.b == 7.5

  let b0 = Big3(10, 20, 30)
  let b1 = c_transform_big3(b0)
  assert b1.a == 11
  assert b1.b == 22
  assert b1.c == 33

  region r {
    let buf = alloc<f64>(4) in r
    buf[0] = 1.0; buf[1] = 2.0; buf[2] = 3.0; buf[3] = 4.0
    let sum_sl = c_sum_slice(buf)
    assert sum_sl == 10.0

    let raw_p = &buf[0] as *mut f64
    c_scale_mut_ptr(raw_p, 4usize, 3.0)
    let sum_ptr = c_sum_ptr(raw_p as *f64, 4usize)
    assert sum_ptr == 30.0

    print_i64(p1.y)
    print_f64(sum_ptr)
  }
}
