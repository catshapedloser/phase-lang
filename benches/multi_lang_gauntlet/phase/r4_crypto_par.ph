// Phase v2.5 — Rosetta Gauntlet R4 (2M-Block ChaCha 2xQR + IEEE CRC32, 15c `par for` + Native RE Primitives)
// Uses native zero-extern RE primitives (`wrapping_add`, `wrapping_mul`, `rotl32`, `rotr32`, `bswap32`) + `par for`.
fn fnv1a_u64(h: u64, x: u64) -> u64 {
  wrapping_mul(h ^ x, 0x00000100000001b3u64)
}

fn sort_f64(arr: &mut [f64], n: usize)
  requires n <= arr.len
{
  for i in 1usize..n {
    let key: f64 = arr[i]
    let mut j: usize = i
    while j > 0usize && arr[j - 1usize] > key {
      arr[j] = arr[j - 1usize]
      j = j - 1usize
    }
    arr[j] = key
  }
}

fn make_crc32_table(tbl: &mut [u32])
  requires tbl.len == 256usize
{
  for i in 0usize..256usize {
    let mut c: u32 = i as u32
    for _k in 0usize..8usize {
      if c & 1u32 != 0u32 {
        c = 0xedb88320u32 ^ c >> 1u32
      } else {
        c = c >> 1u32
      }
    }
    tbl[i] = c
  }
}

#tile(15)
fn run_crypto_par(out: &mut [u32], tbl: &[u32])
  requires tbl.len == 256usize
{
  par for i in 0usize..out.len {
    let iu: u32 = i as u32
    let mut a: u32 = wrapping_add(wrapping_mul(iu, 0x9e3779b1u32), 0x61707865u32)
    let mut b: u32 = wrapping_add(wrapping_mul(iu, 0x85ebca77u32), 0x3320646eu32)
    let mut c: u32 = wrapping_add(wrapping_mul(iu, 0xc2b2ae3du32), 0x79622d32u32)
    let mut d: u32 = wrapping_add(wrapping_mul(iu, 0x27d4eb2fu32), 0x6b206574u32)
    // 2 ChaCha quarter-rounds using native `wrapping_add`, `rotl32`, `rotr32`
    a = wrapping_add(a, b)
    d = rotl32(d ^ a, 16u32)
    c = wrapping_add(c, d)
    b = rotl32(b ^ c, 12u32)
    a = wrapping_add(a, b)
    d = rotl32(d ^ a, 8u32)
    c = wrapping_add(c, d)
    b = rotr32(b ^ c, 25u32)
    a = wrapping_add(a, b)
    d = rotl32(d ^ a, 16u32)
    c = wrapping_add(c, d)
    b = rotl32(b ^ c, 12u32)
    a = wrapping_add(a, b)
    d = rotl32(d ^ a, 8u32)
    c = wrapping_add(c, d)
    b = rotr32(b ^ c, 25u32)
    // Inline IEEE 802.3 CRC32 over 16 bytes (a, b, c, d) — uses native `bswap32` (ARM64 `rev`) on `a`
    let a_be: u32 = bswap32(a)
    let mut crc: u32 = 0xffffffffu32
    crc = crc >> 8u32 ^ tbl[((crc ^ a_be >> 24u32) & 255u32) as usize]
    crc = crc >> 8u32 ^ tbl[((crc ^ a_be >> 16u32 & 255u32) & 255u32) as usize]
    crc = crc >> 8u32 ^ tbl[((crc ^ a_be >> 8u32 & 255u32) & 255u32) as usize]
    crc = crc >> 8u32 ^ tbl[((crc ^ a_be & 255u32) & 255u32) as usize]
    crc = crc >> 8u32 ^ tbl[((crc ^ b & 255u32) & 255u32) as usize]
    crc = crc >> 8u32 ^ tbl[((crc ^ b >> 8u32 & 255u32) & 255u32) as usize]
    crc = crc >> 8u32 ^ tbl[((crc ^ b >> 16u32 & 255u32) & 255u32) as usize]
    crc = crc >> 8u32 ^ tbl[((crc ^ b >> 24u32 & 255u32) & 255u32) as usize]
    crc = crc >> 8u32 ^ tbl[((crc ^ c & 255u32) & 255u32) as usize]
    crc = crc >> 8u32 ^ tbl[((crc ^ c >> 8u32 & 255u32) & 255u32) as usize]
    crc = crc >> 8u32 ^ tbl[((crc ^ c >> 16u32 & 255u32) & 255u32) as usize]
    crc = crc >> 8u32 ^ tbl[((crc ^ c >> 24u32 & 255u32) & 255u32) as usize]
    crc = crc >> 8u32 ^ tbl[((crc ^ d & 255u32) & 255u32) as usize]
    crc = crc >> 8u32 ^ tbl[((crc ^ d >> 8u32 & 255u32) & 255u32) as usize]
    crc = crc >> 8u32 ^ tbl[((crc ^ d >> 16u32 & 255u32) & 255u32) as usize]
    crc = crc >> 8u32 ^ tbl[((crc ^ d >> 24u32 & 255u32) & 255u32) as usize]
    out[i] = crc ^ 0xffffffffu32
  }
}

pub fn main() -> i32 {
  let n: usize = 2000000usize
  let warmup: usize = 3usize
  let reps: usize = 7usize
  region mem {
    let mut tbl = alloc<u32>(256usize) in mem
    let mut out = alloc<u32>(n) in mem
    let mut times = alloc<f64>(reps) in mem
    make_crc32_table(tbl)
    let mut chk: u64 = 0u64
    for r in 0usize..warmup + reps {
      let t0: u64 = now_ns()
      run_crypto_par(out, tbl)
      let t1: u64 = now_ns()
      if r >= warmup {
        times[r - warmup] = (t1 - t0) as f64 / 1000000.0
      }
      if r + 1usize == warmup + reps {
        let mut h: u64 = 0xcbf29ce484222325u64
        for i in 0usize..n {
          h = fnv1a_u64(h, out[i] as u64)
        }
        chk = h
      }
    }
    sort_f64(times, reps)
    print_str("PHASE_RESULT r4_15c_lut_par")
    print_f64(times[reps / 2usize])
    print_f64(times[0usize])
    print_f64(times[reps - 1usize])
    print_i64((chk >> 32u64 & 0xffffffffu64) as i64)
    print_i64((chk & 0xffffffffu64) as i64)
    print_i64(reps as i64)
  }
  0i32
}
