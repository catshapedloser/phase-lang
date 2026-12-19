use std::time::Instant;

const N: usize = 2_000_000;
const BUCKETS: usize = 256;

fn fill_xorshift32(arr: &mut [u32], seed: u32) {
    let mut x = seed;
    for slot in arr.iter_mut() {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *slot = x;
    }
}

fn radix_pass(src: &[u32], dst: &mut [u32], counts: &mut [u32; BUCKETS], shift: u32) {
    counts.fill(0);
    for &v in src.iter() {
        counts[((v >> shift) & 0xff) as usize] += 1;
    }
    let mut total = 0u32;
    for c in counts.iter_mut() {
        let count = *c;
        *c = total;
        total += count;
    }
    for &v in src.iter() {
        let bucket = ((v >> shift) & 0xff) as usize;
        let pos = counts[bucket] as usize;
        counts[bucket] = (pos + 1) as u32;
        dst[pos] = v;
    }
}

fn verify_sorted(arr: &[u32]) -> i32 {
    let mut ok = 1;
    let mut prev = arr[0];
    for &cur in arr.iter().skip(1) {
        if cur < prev {
            ok = 0;
        }
        prev = cur;
    }
    ok
}

fn compute_checksum(arr: &[u32]) -> i64 {
    let mut chk: i64 = 0;
    let mut i = 0usize;
    while i < N {
        chk = (chk * 31 + arr[i] as i64) & 0x7fffffff;
        i += 1000;
    }
    chk = (chk * 31 + arr[0] as i64) & 0x7fffffff;
    chk = (chk * 31 + arr[N - 1] as i64) & 0x7fffffff;
    chk
}

fn main() {
    let mut src = vec![0u32; N];
    let mut dst = vec![0u32; N];
    let mut counts = [0u32; BUCKETS];

    fill_xorshift32(&mut src, 0x12345678u32);

    let t0 = Instant::now();
    radix_pass(&src, &mut dst, &mut counts, 0);
    radix_pass(&dst, &mut src, &mut counts, 8);
    radix_pass(&src, &mut dst, &mut counts, 16);
    radix_pass(&dst, &mut src, &mut counts, 24);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let sorted = verify_sorted(&src);
    let chk = compute_checksum(&src);
    println!("checksum={} sorted={} ms={:.3}", chk, sorted, ms);
}
