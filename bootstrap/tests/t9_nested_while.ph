pub fn main() -> i64 { let mut i: i64 = 1; let mut total: i64 = 0; while i <= 10 { let mut j: i64 = 1; while j <= i { total = total + j; j = j + 1; } i = i + 1; } return total; }
