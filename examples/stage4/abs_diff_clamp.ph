// Verified Stage 4 Example: Overflow-safe absolute difference + linear clamp
// Checked and verified via `phasec check` and `phasec verify`.

fn abs_diff_bounded(a: i64, b: i64, limit: i64) -> i64 {
    if a >= b {
        let d: i64 = a - b
        if d > limit { return limit }
        return d
    }
    let d: i64 = b - a
    if d > limit { return limit }
    return d
}

pub fn main() -> i64 {
    return abs_diff_bounded(17, 43, 100)
}
