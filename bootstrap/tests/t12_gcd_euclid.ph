fn gcd(a: i64, b: i64) -> i64 { let mut x: i64 = a; let mut y: i64 = b; while x != y { if x > y { x = x - y; } else { y = y - x; } } return x; } pub fn main() -> i64 { return gcd(48, 18); }
