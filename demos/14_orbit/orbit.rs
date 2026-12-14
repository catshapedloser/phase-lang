use std::io::{self, Write};
use std::time::Instant;
fn main() {
    let verify = std::env::args().len() > 1;
    let mut buf = vec![0u32; 768 * 432];
    for _ in 0..6 {
        let mut total = 0;
        let mut hash = 0u64;
        for k in 0..8 {
            let a = -0.82 + k as f64 * 0.0078125;
            let start = Instant::now();
            for (i, v) in buf.iter_mut().enumerate() {
                let mut x = ((i % 768) as f64 - 384.0) / 256.0;
                let mut y = ((i / 768) as f64 - 216.0) / 256.0;
                let mut n = 0;
                while n < 192 {
                    let xx = x * x;
                    let yy = y * y;
                    if xx + yy > 4.0 {
                        break;
                    }
                    y = (x + x) * y + 0.15625;
                    x = xx - yy + a;
                    n += 1;
                }
                *v = n;
            }
            total += start.elapsed().as_nanos();
            for (j, v) in buf.iter().enumerate() {
                hash += *v as u64 * (j as u64 + 1)
            }
            if verify {
                io::stdout()
                    .write_all(&buf.iter().map(|v| *v as u8).collect::<Vec<_>>())
                    .unwrap();
            }
        }
        if verify {
            return;
        }
        println!("{total}\n{hash}");
    }
}
