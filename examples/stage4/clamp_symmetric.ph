// Verified Stage 4 Example: Symmetric range clamp in [-radius, +radius]
// Checked and verified via `phasec check` and `phasec verify`.

fn clamp_sym(x: i64, radius: i64) -> i64 {
    if radius < 0 { return 0 }
    if x < (0 - radius) { return 0 - radius }
    if x > radius { return radius }
    return x
}

pub fn main() -> i64 {
    return clamp_sym(42, 10)
}
