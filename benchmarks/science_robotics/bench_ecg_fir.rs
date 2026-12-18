fn main() {
    let n: usize = 16_000_000;
    let mut x = vec![0.0f64; n];
    let mut y = vec![0.0f64; n];

    for i in 0..n {
        let phase = (i as i64) % 256;
        let v = if phase == 40 {
            0.25f64
        } else if phase == 100 {
            -0.35f64
        } else if phase == 102 {
            1.85f64
        } else if phase == 104 {
            -0.55f64
        } else if phase == 150 {
            0.40f64
        } else {
            0.02f64 * ((phase % 17) as f64 - 8.0f64)
        };
        x[i] = v;
    }

    let n_end = n - 8;
    for i in 8..n_end {
        let s0 = 0.015 * (x[i - 8] + x[i + 8]) + 0.025 * (x[i - 7] + x[i + 7]);
        let s1 = 0.040 * (x[i - 6] + x[i + 6]) + 0.055 * (x[i - 5] + x[i + 5]);
        let s2 = 0.070 * (x[i - 4] + x[i + 4]) + 0.085 * (x[i - 3] + x[i + 3]);
        let s3 = 0.095 * (x[i - 2] + x[i + 2]) + 0.105 * (x[i - 1] + x[i + 1]);
        y[i] = (s0 + s1) + (s2 + s3) + 0.120 * x[i];
    }

    let mut chk: i64 = 0;
    let mut k = 8usize;
    while k < n_end {
        chk += (y[k] * 1000.0f64) as i64;
        k += 1000;
    }
    println!("{chk}");
}
