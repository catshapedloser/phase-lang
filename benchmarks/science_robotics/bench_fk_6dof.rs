#[inline(always)]
fn fast_sin(x: f64) -> f64 {
    let x2 = x * x;
    x * (1.0 - x2 * (0.16666666666666666 - x2 * 0.008333333333333333))
}

#[inline(always)]
fn fast_cos(x: f64) -> f64 {
    let x2 = x * x;
    1.0 - x2 * (0.5 - x2 * 0.041666666666666664)
}

fn main() {
    let n: usize = 2_000_000;
    let mut out_x = vec![0.0f64; n];
    let mut out_y = vec![0.0f64; n];
    let mut out_z = vec![0.0f64; n];

    for i in 0..n {
        let base = ((i % 1000) as f64) * 0.001 - 0.5;
        let q1 = base;
        let q2 = base * 0.8 + 0.1;
        let q3 = base * 0.6 - 0.2;
        let q4 = base * 0.5 + 0.15;
        let q5 = base * 0.4 - 0.1;
        let q6 = base * 0.3 + 0.05;

        let (c1, s1) = (fast_cos(q1), fast_sin(q1));
        let (c2, s2) = (fast_cos(q2), fast_sin(q2));
        let (c23, s23) = (fast_cos(q2 + q3), fast_sin(q2 + q3));
        let (c4, s4) = (fast_cos(q4), fast_sin(q4));
        let (c5, s5) = (fast_cos(q5), fast_sin(q5));
        let c6 = fast_cos(q6);

        let r_arm = 0.425 * c2 + 0.392 * c23 + 0.094 * (c23 * c5 - s23 * s5 * c4);
        let z_arm = 0.089 + 0.425 * s2 + 0.392 * s23 + 0.094 * (s23 * c5 + c23 * s5 * c4);
        let wrist_lat = 0.109 + 0.082 * s4 * s5 + 0.015 * c6;

        out_x[i] = c1 * r_arm - s1 * wrist_lat;
        out_y[i] = s1 * r_arm + c1 * wrist_lat;
        out_z[i] = z_arm;
    }

    let mut chk: i64 = 0;
    let mut k = 0usize;
    while k < n {
        chk += ((out_x[k] + out_y[k] + out_z[k]) * 10000.0) as i64;
        k += 500;
    }
    println!("{chk}");
}
