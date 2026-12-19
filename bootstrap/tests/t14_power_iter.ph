fn pow_i(base: i64, exp: i64) -> i64 { let mut r: i64 = 1; let mut e: i64 = exp; while e > 0 { r = r * base; e = e - 1; } return r; } pub fn main() -> i64 { return pow_i(3, 5); }
