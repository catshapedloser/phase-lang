// Phase v2.5 — Rosetta Gauntlet R3b (4096x4096 2-Bit Packed Ternary GEMV, 15c `par for` T-MAC LUT)
// Zero `extern "C"`, exact 64-bit FNV-1a checksum parity (`0xd8228648a4911a33`).
fn mix32(x0: u32) -> u32 {
  let mut x: u32 = x0 ^ x0 >> 16u32
  x = wrapping_mul(x, 0x7feb352du32)
  x = x ^ x >> 15u32
  x = wrapping_mul(x, 0x846ca68bu32)
  x ^ x >> 16u32
}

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

fn dec2(c: usize) -> i32 {
  if c == 1usize {
    1i32
  } else if c == 2usize {
    -1i32
  } else {
    0i32
  }
}

fn build_lut(x: &[i32], lut: &mut [i32])
  requires x.len == 4096usize
  requires lut.len == 262144usize
{
  for b in 0usize..1024usize {
    let x0: i32 = x[b * 4usize]
    let x1: i32 = x[b * 4usize + 1usize]
    let x2: i32 = x[b * 4usize + 2usize]
    let x3: i32 = x[b * 4usize + 3usize]
    let base: usize = b * 256usize
    for code in 0usize..256usize {
      let s: i32 = dec2(code & 3usize) * x0 + dec2(code >> 2usize & 3usize) * x1 + dec2(code >> 4usize & 3usize) * x2 + dec2(code >> 6usize & 3usize) * x3
      lut[base + code] = s
    }
  }
}

#tile(15)
fn ternary_lut_par(wt: &[u8], lut: &[i32], y: &mut [i32])
  requires wt.len == 4194304usize
  requires lut.len == 262144usize
  requires y.len == 4096usize
{
  par for row in 0usize..4096usize {
    let wbase: usize = row * 1024usize
    let mut s0: i32 = 0i32
    let mut s1: i32 = 0i32
    let mut s2: i32 = 0i32
    let mut s3: i32 = 0i32
    for q in 0usize..256usize {
      let b: usize = q * 4usize
      s0 = s0 + lut[b * 256usize + wt[wbase + b] as usize]
      s1 = s1 + lut[(b + 1usize) * 256usize + wt[wbase + b + 1usize] as usize]
      s2 = s2 + lut[(b + 2usize) * 256usize + wt[wbase + b + 2usize] as usize]
      s3 = s3 + lut[(b + 3usize) * 256usize + wt[wbase + b + 3usize] as usize]
    }
    y[row] = s0 + s1 + (s2 + s3)
  }
}

pub fn main() -> i32 {
  let m: usize = 4096usize
  let k: usize = 4096usize
  let kbytes: usize = 1024usize
  let warmup: usize = 3usize
  let reps: usize = 7usize
  region mem {
    let mut wt = alloc<u8>(m * kbytes) in mem
    let mut x = alloc<i32>(k) in mem
    let mut y = alloc<i32>(m) in mem
    let mut lut = alloc<i32>(kbytes * 256usize) in mem
    let mut times = alloc<f64>(reps) in mem
    for i in 0usize..m * kbytes {
      wt[i] = (mix32(wrapping_add(i as u32, 31337u32)) >> 16u32 & 255u32) as u8
    }
    for c in 0usize..k {
      x[c] = (mix32(wrapping_add(c as u32, 55555u32)) >> 16u32 & 255u32) as i32 - 128i32
    }
    let mut chk: u64 = 0u64
    for r in 0usize..warmup + reps {
      let t0: u64 = now_ns()
      build_lut(x, lut)
      ternary_lut_par(wt, lut, y)
      let t1: u64 = now_ns()
      if r >= warmup {
        times[r - warmup] = (t1 - t0) as f64 / 1000000.0
      }
      if r + 1usize == warmup + reps {
        let mut h: u64 = 0xcbf29ce484222325u64
        for row in 0usize..m {
          h = fnv1a_u64(h, y[row] as u32 as u64)
        }
        chk = h
      }
    }
    sort_f64(times, reps)
    print_str("PHASE_RESULT r3_ternary_15c_lut_par")
    print_f64(times[reps / 2usize])
    print_f64(times[0usize])
    print_f64(times[reps - 1usize])
    print_i64((chk >> 32u64 & 0xffffffffu64) as i64)
    print_i64((chk & 0xffffffffu64) as i64)
    print_i64(reps as i64)
  }
  0i32
}
