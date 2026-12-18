fn matmul(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = acc;
        }
    }
}

fn main() {
    let n: usize = 384;
    let mut a = vec![0.0f32; n * n];
    let mut b = vec![0.0f32; n * n];
    let mut c = vec![0.0f32; n * n];
    for i in 0..(n * n) {
        a[i] = ((i % 17) as f32) * 0.0625f32;
        b[i] = ((i % 13) as f32) * 0.0625f32;
    }
    matmul(&a, &b, &mut c, n, n, n);
    let mut sum = 0.0f64;
    for &v in &c { sum += v as f64; }
    println!("{}", sum as i64);
}
