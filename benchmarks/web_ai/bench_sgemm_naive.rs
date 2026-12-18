use std::time::Instant;

fn naive_rust_sgemm(a: &[f32], b: &[f32], c: &mut [f32], n: usize) {
    c.fill(0.0f32);
    for i in 0..n {
        let ci = &mut c[i * n..(i + 1) * n];
        let ai = &a[i * n..(i + 1) * n];
        for k in 0..n {
            let aik = ai[k];
            let bk = &b[k * n..(k + 1) * n];
            for j in 0..n {
                ci[j] += aik * bk[j];
            }
        }
    }
}

fn main() {
    let n: usize = 512;
    let nn = n * n;
    let mut iters: usize = 10;
    let args: Vec<String> = std::env::args().collect();
    let mut idx = 1;
    while idx < args.len() {
        if args[idx] == "--iters" && idx + 1 < args.len() {
            iters = args[idx + 1].parse().unwrap_or(10);
            idx += 2;
        } else {
            idx += 1;
        }
    }

    let mut a = vec![0.0f32; nn];
    let mut b = vec![0.0f32; nn];
    let mut c = vec![0.0f32; nn];
    for i in 0..n {
        for k in 0..n {
            a[i * n + k] = (((i * 17 + k * 31) % 7) as i32 - 3) as f32;
            b[i * n + k] = (((i * 23 + k * 13) % 7) as i32 - 3) as f32;
        }
    }

    naive_rust_sgemm(&a, &b, &mut c, n);
    let t0 = Instant::now();
    for _ in 0..iters {
        naive_rust_sgemm(&a, &b, &mut c, n);
    }
    let ms_per_iter = (t0.elapsed().as_secs_f64() * 1000.0) / (iters as f64);

    let mut acc: i64 = 0;
    for (i, &v) in c.iter().enumerate() {
        acc += (v as i64) * ((i % 13 + 1) as i64);
    }
    println!("{:.4} {}", ms_per_iter, acc);
}
