// Verified Stage 4 Example: Overflow-safe midpoint + range clamp
// Checked and verified via `phasec check` and `phasec verify`.

fn safe_midpoint(lo: i64, hi: i64) -> i64 {
    if hi < lo { return lo }
    return lo + ((hi - lo) / 2)
}

fn clamp_i64(x: i64, lo: i64, hi: i64) -> i64 {
    if x < lo { return lo }
    if x > hi { return hi }
    return x
}

pub fn main() -> i64 {
    let m: i64 = safe_midpoint(10, 50)
    return clamp_i64(m, 0, 100)
}
