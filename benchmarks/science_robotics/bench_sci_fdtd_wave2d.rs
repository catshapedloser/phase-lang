const W: usize = 256;
const H: usize = 256;
const N: usize = W * H;
const STEPS: usize = 80;

fn init_medium(c2: &mut [f64]) {
    for y in 0..H {
        let row = y * W;
        let dy = (y as i64) - 128;
        let dy2 = dy * dy;
        let base = if y < 88 {
            0.15
        } else if y < 176 {
            0.19
        } else {
            0.13
        };
        for x in 0..W {
            let dx = (x as i64) - 128;
            let r2 = dx * dx + dy2;
            c2[row + x] = if r2 <= 676 { 0.22 } else { base };
        }
    }
}

fn fdtd_step(u_prev: &[f64], u_curr: &[f64], u_next: &mut [f64], c2: &[f64]) {
    for idx in 0..N {
        let y = idx >> 8;
        let x = idx & 255;
        if y >= 1 && y < 255 && x >= 1 && x < 255 {
            let center = u_curr[idx];
            let lap = u_curr[idx - 1]
                + u_curr[idx + 1]
                + u_curr[idx - 256]
                + u_curr[idx + 256]
                - 4.0 * center;
            let damp = if y < 8 || y >= 248 || x < 8 || x >= 248 {
                0.996
            } else {
                1.0
            };
            u_next[idx] = damp * (2.0 * center - u_prev[idx] + c2[idx] * lap);
        } else {
            u_next[idx] = 0.0;
        }
    }
}

fn checksum_field(u: &[f64]) -> i64 {
    let mut sum: i64 = 0;
    for idx in 0..N {
        let q = (u[idx] * 1_000_000.0) as i64;
        let w = ((idx % 131) + 1) as i64;
        sum = sum.wrapping_add(q.wrapping_mul(w));
    }
    sum
}

fn main() {
    let mut u0 = vec![0.0_f64; N];
    let mut u1 = vec![0.0_f64; N];
    let mut u2 = vec![0.0_f64; N];
    let mut c2 = vec![0.0_f64; N];

    init_medium(&mut c2);

    let src1 = 100 * W + 100;
    let src2 = 100 * W + 156;

    for t in 0..STEPS {
        let d = ((t as f64) - 12.0) * 0.22;
        let a = d * d;
        let amp = (1.0 - 2.0 * a) / (1.0 + a * a * 2.5);
        match t % 3 {
            0 => {
                u1[src1] += amp;
                u1[src2] += amp;
                fdtd_step(&u0, &u1, &mut u2, &c2);
            }
            1 => {
                u2[src1] += amp;
                u2[src2] += amp;
                fdtd_step(&u1, &u2, &mut u0, &c2);
            }
            _ => {
                u0[src1] += amp;
                u0[src2] += amp;
                fdtd_step(&u2, &u0, &mut u1, &c2);
            }
        }
    }

    let ck = match (STEPS - 1) % 3 {
        0 => checksum_field(&u2),
        1 => checksum_field(&u0),
        _ => checksum_field(&u1),
    };
    println!("{}", ck);
}
