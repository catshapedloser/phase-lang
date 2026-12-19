// Verified Stage 4 Example: Branch-safe saturating subtraction (clamps at 0)
// Checked and verified via `phasec check` and `phasec verify`.

fn sat_sub(a: i64, b: i64) -> i64 {
    if a <= b { return 0 }
    return a - b
}

pub fn main() -> i64 {
    let r1: i64 = sat_sub(25, 10)
    let r2: i64 = sat_sub(4, 19)
    return r1 + r2
}
