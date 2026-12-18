fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

fn main() {
    let n: usize = 16000000;
    let mut a = vec![0.0f64; n];
    let mut b = vec![0.0f64; n];
    for i in 0..n {
        a[i] = ((i % 97) as f64) * 0.01;
        b[i] = ((i % 89) as f64) * 0.01;
    }
    println!("{}", dot(&a, &b) as i64);
}
