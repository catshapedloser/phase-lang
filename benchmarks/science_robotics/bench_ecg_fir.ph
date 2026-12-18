// Medical/Bio benchmark: 16M-sample 17-tap symmetric FIR ECG filter (f64)
// Uses Phase `region` zero-overhead arena + `par for` across cores.

fn main() -> i32 {
    let n: usize = 16000000;
    region r {
        let mut x: &mut [f64] = alloc<f64>(n) in r;
        let mut y: &mut [f64] = alloc<f64>(n) in r;

        par for i in 0..n {
            let phase: i64 = (i as i64) % 256;
            let mut v: f64 = 0.05;
            if phase == 40 {
                v = 0.25;
            } else if phase == 100 {
                v = -0.35;
            } else if phase == 102 {
                v = 1.85;
            } else if phase == 104 {
                v = -0.55;
            } else if phase == 150 {
                v = 0.40;
            } else {
                v = 0.02 * (((phase % 17) as f64) - 8.0);
            }
            x[i] = v;
        }

        let n_end: usize = n - 8;
        par for i in 8..n_end {
            let s0: f64 = 0.015 * (x[i - 8] + x[i + 8]) + 0.025 * (x[i - 7] + x[i + 7]);
            let s1: f64 = 0.040 * (x[i - 6] + x[i + 6]) + 0.055 * (x[i - 5] + x[i + 5]);
            let s2: f64 = 0.070 * (x[i - 4] + x[i + 4]) + 0.085 * (x[i - 3] + x[i + 3]);
            let s3: f64 = 0.095 * (x[i - 2] + x[i + 2]) + 0.105 * (x[i - 1] + x[i + 1]);
            y[i] = (s0 + s1) + (s2 + s3) + 0.120 * x[i];
        }

        let mut chk: i64 = 0;
        let mut k: usize = 8;
        while k < n_end {
            chk = chk + ((y[k] * 1000.0) as i64);
            k = k + 1000;
        }
        print_i64(chk);
    }
    return 0;
}
