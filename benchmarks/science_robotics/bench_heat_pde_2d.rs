fn main() {
    let w: usize = 1024;
    let h: usize = 1024;
    let total: usize = w * h;
    let steps: usize = 40;
    let alpha: f64 = 0.2;

    let mut u0 = vec![0.0f64; total];
    let mut u1 = vec![0.0f64; total];

    for y in 0..h {
        for x in 0..w {
            let v: f64 = if y == 0 || x == 0 {
                100.0
            } else if y > 400 && y < 624 && x > 400 && x < 624 {
                500.0
            } else {
                ((x + y) % 64) as f64
            };
            u0[y * w + x] = v;
            u1[y * w + x] = v;
        }
    }

    for s in 0..steps {
        let (src, dst) = if (s & 1) == 0 {
            (&u0, &mut u1)
        } else {
            (&u1, &mut u0)
        };
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let c = src[y * w + x];
                let lap = src[y * w + (x - 1)]
                    + src[y * w + (x + 1)]
                    + src[(y - 1) * w + x]
                    + src[(y + 1) * w + x]
                    - 4.0 * c;
                dst[y * w + x] = c + alpha * lap;
            }
        }
    }

    let mut chk: i64 = 0;
    let mut i: usize = 0;
    while i < total {
        chk += (u0[i] * 1000.0) as i64;
        i += 997;
    }
    println!("{}", chk);
}
