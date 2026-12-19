pub fn safe_mul_div(a: i64, b: i64, d: i64) -> i64
    requires a >= 0
    requires a <= 1000
    requires b >= 0
    requires b <= 1000
    requires d >= 1
    requires d <= 100
{
    return (a * b) / d
}

pub fn main() -> i64 {
    let q: i64 = safe_mul_div(250, 40, 25)
    if q != 400 {
        return 1
    }
    return 0
}
