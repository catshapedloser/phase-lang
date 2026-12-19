fn add3(a: i64, b: i64, c: i64) -> i64 { return a + b + c; } fn sq(x: i64) -> i64 { return x * x; } pub fn main() -> i64 { return sq(add3(2, 3, 4)); }
