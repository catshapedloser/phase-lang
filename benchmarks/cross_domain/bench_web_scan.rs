fn scan_http_tokens(buf: &[u8]) -> i64 {
    let mut hash: u64 = 14695981039346656037;
    let mut tokens: i64 = 0;
    for &b in buf {
        hash = (hash ^ (b as u64)).wrapping_mul(1099511628211);
        if b == 10 || b == 32 || b == 58 {
            tokens += 1;
        }
    }
    ((hash & 0x7FFFFFFF) as i64) + tokens
}

fn main() {
    let n: usize = 32000000;
    let mut buf = vec![0u8; n];
    for i in 0..n {
        let m = i % 16;
        buf[i] = if m == 0 { 10 } else if m == 5 { 58 } else if m == 9 { 32 } else { (65 + (i % 26)) as u8 };
    }
    println!("{}", scan_http_tokens(&buf));
}
