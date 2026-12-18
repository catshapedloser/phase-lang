const N_KEYS: usize = 2_000_000;
const SEED_U32: u32 = 2_654_435_769;

fn fill_xorshift32(arr: &mut [u32], seed: u32) {
    let mut state = seed;
    for slot in arr.iter_mut() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        *slot = state;
    }
}

fn radix_pass(src: &[u32], dst: &mut [u32], counts: &mut [u32; 256], shift: u32) {
    counts.fill(0);
    for &v in src.iter() {
        let bucket = ((v >> shift) & 255) as usize;
        counts[bucket] += 1;
    }
    let mut total: u32 = 0;
    for c in counts.iter_mut() {
        let cur = *c;
        *c = total;
        total += cur;
    }
    for &v in src.iter() {
        let bucket = ((v >> shift) & 255) as usize;
        let pos = counts[bucket] as usize;
        counts[bucket] = (pos + 1) as u32;
        dst[pos] = v;
    }
}

fn verify_sorted(arr: &[u32]) -> i64 {
    let mut ok: i64 = 1;
    let mut prev: u32 = 0;
    for (i, &cur) in arr.iter().enumerate() {
        if i > 0 && cur < prev {
            ok = 0;
        }
        prev = cur;
    }
    ok
}

fn weighted_checksum(arr: &[u32]) -> i64 {
    let mut acc: u64 = 0;
    for (i, &v) in arr.iter().enumerate() {
        acc = acc.wrapping_add(((i + 1) as u64).wrapping_mul(v as u64));
    }
    acc as i64
}

fn main() {
    let mut src = vec![0u32; N_KEYS];
    let mut dst = vec![0u32; N_KEYS];
    let mut counts = [0u32; 256];

    fill_xorshift32(&mut src, SEED_U32);

    radix_pass(&src, &mut dst, &mut counts, 0);
    radix_pass(&dst, &mut src, &mut counts, 8);
    radix_pass(&src, &mut dst, &mut counts, 16);
    radix_pass(&dst, &mut src, &mut counts, 24);

    let sorted = verify_sorted(&src);
    let checksum = weighted_checksum(&src);

    println!("sorted={}\n{}", sorted, checksum);
}
