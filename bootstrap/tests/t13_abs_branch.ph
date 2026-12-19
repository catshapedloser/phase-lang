fn abs_diff(a: i64, b: i64) -> i64 { if a > b { return a - b; } return b - a; } pub fn main() -> i64 { return abs_diff(12, 35) + abs_diff(40, 7); }
