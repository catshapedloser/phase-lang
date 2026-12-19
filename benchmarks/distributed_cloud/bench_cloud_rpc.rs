use std::time::Instant;

const MAGIC: u32 = 0x43525050;
const VER: u16 = 1;

#[inline(always)]
fn fnv1a64(p: &[u8]) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for &b in p {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

#[inline(always)]
fn hdr_crc32(p: &[u8]) -> u32 {
    let mut x: u32 = 0x811c9dc5;
    for i in 0..20 {
        x ^= p[i] as u32;
        x = x.wrapping_mul(0x01000193);
    }
    x
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn main() {
    let n: u32 = 500_000;
    let mut ring: Vec<(u64, u32)> = Vec::with_capacity(512);
    for s in 0..64u32 {
        for v in 0..8u32 {
            ring.push((splitmix64(((s as u64) << 32) | (v as u64)), s));
        }
    }
    ring.sort_by_key(|a| a.0);

    let mut wire = [0u8; 64];
    let mut payload = [0u8; 32];
    let mut q = [0u64; 1024];
    let mut head: usize = 0;
    let mut tail: usize = 0;
    let mut fold: u64 = 0;

    let t0 = Instant::now();
    for i in 0..n {
        for b in 0..32u32 {
            payload[b as usize] = (i.wrapping_add(b * 17) & 0xFF) as u8;
        }
        let op = (i & 0xFFFF) as u16;
        let ph = fnv1a64(&payload);
        wire[0..4].copy_from_slice(&MAGIC.to_le_bytes());
        wire[4..6].copy_from_slice(&VER.to_le_bytes());
        wire[6..8].copy_from_slice(&op.to_le_bytes());
        wire[8..12].copy_from_slice(&1u32.to_le_bytes());
        wire[12..16].copy_from_slice(&i.to_le_bytes());
        wire[16..20].copy_from_slice(&32u32.to_le_bytes());
        let crc = hdr_crc32(&wire);
        wire[20..24].copy_from_slice(&crc.to_le_bytes());
        wire[24..32].copy_from_slice(&ph.to_le_bytes());
        wire[32..64].copy_from_slice(&payload);

        let rm = u32::from_le_bytes(wire[0..4].try_into().unwrap());
        let rplen = u32::from_le_bytes(wire[16..20].try_into().unwrap()) as usize;
        let rcrc = u32::from_le_bytes(wire[20..24].try_into().unwrap());
        let rph = u64::from_le_bytes(wire[24..32].try_into().unwrap());
        if rm != MAGIC || rcrc != hdr_crc32(&wire) || fnv1a64(&wire[32..32 + rplen]) != rph {
            panic!("verify failed");
        }
        let mut lo = 0usize;
        let mut hi = ring.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if ring[mid].0 < rph { lo = mid + 1; } else { hi = mid; }
        }
        let shard = ring[if lo == ring.len() { 0 } else { lo }].1;
        q[head & 1023] = rph ^ (shard as u64);
        head += 1;
        fold ^= q[tail & 1023];
        tail += 1;
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("lang=Rust ms={:.3} checksum=0x{:016x} frames={}", ms, fold, n);
}
