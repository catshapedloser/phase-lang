// Phase v2.5 — Rosetta Gauntlet R2 (4096x4096 3x3 Stencil + 256-Bin Histogram, 1T `#simd`)
// Zero `extern "C"`, exact 64-bit FNV-1a parity across all 7 languages.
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

#simd
fn stencil_1t(img: &[u8], out: &mut [u8], hist: &mut [u32])
  requires img.len == 16777216usize
  requires out.len == 16777216usize
  requires hist.len == 256usize
{
  let w: usize = 4096usize
  let h: usize = 4096usize
  for b in 0usize..256usize {
    hist[b] = 0u32
  }
  // Top border row y = 0
  for x in 0usize..w {
    let v: u8 = img[x]
    out[x] = v
    hist[v as usize] = hist[v as usize] + 1u32
  }
  // Interior rows: decoupled `#simd` stencil + L1-hot row histogram
  for y in 1usize..h - 1usize {
    let row: usize = y * w
    let r0: usize = row - w
    let r2: usize = row + w
    out[row] = img[row]
    out[row + w - 1usize] = img[row + w - 1usize]
    for x in 1usize..w - 1usize {
      let p00: i32 = img[r0 + x - 1usize] as i32
      let p01: i32 = img[r0 + x] as i32
      let p02: i32 = img[r0 + x + 1usize] as i32
      let p10: i32 = img[row + x - 1usize] as i32
      let p11: i32 = img[row + x] as i32
      let p12: i32 = img[row + x + 1usize] as i32
      let p20: i32 = img[r2 + x - 1usize] as i32
      let p21: i32 = img[r2 + x] as i32
      let p22: i32 = img[r2 + x + 1usize] as i32
      let blur: i32 = p00 + (p01 << 1i32) + p02 + (p10 << 1i32) + (p11 << 2i32) + (p12 << 1i32) + p20 + (p21 << 1i32) + p22 >> 4i32
      let gx: i32 = p02 + (p12 << 1i32) + p22 - (p00 + (p10 << 1i32) + p20)
      let gy: i32 = p20 + (p21 << 1i32) + p22 - (p00 + (p01 << 1i32) + p02)
      let agx: i32 = if gx < 0i32 {
        -gx
      } else {
        gx
      }
      let agy: i32 = if gy < 0i32 {
        -gy
      } else {
        gy
      }
      let edge: i32 = agx + agy >> 3i32
      let v: i32 = blur + edge
      out[row + x] = (if v > 255i32 {
        255i32
      } else {
        v
      }) as u8
    }
    for x in 0usize..w {
      let px: usize = out[row + x] as usize
      hist[px] = hist[px] + 1u32
    }
  }
  // Bottom border row y = h - 1
  let last_row: usize = (h - 1usize) * w
  for x in 0usize..w {
    let v: u8 = img[last_row + x]
    out[last_row + x] = v
    hist[v as usize] = hist[v as usize] + 1u32
  }
}

pub fn main() -> i32 {
  let n: usize = 16777216usize
  let warmup: usize = 3usize
  let reps: usize = 7usize
  region mem {
    let mut img = alloc<u8>(n) in mem
    let mut out = alloc<u8>(n) in mem
    let mut hist = alloc<u32>(256usize) in mem
    let mut times = alloc<f64>(reps) in mem
    for i in 0usize..n {
      img[i] = (mix32(wrapping_add(i as u32, 0x12345u32)) >> 16u32 & 255u32) as u8
    }
    let mut chk: u64 = 0u64
    for r in 0usize..warmup + reps {
      let t0: u64 = now_ns()
      stencil_1t(img, out, hist)
      let mut total_sum: u64 = 0u64
      let mut bright: u64 = 0u64
      let mut cum: u64 = 0u64
      let mut median_bin: u64 = 255u64
      let mut found: bool = false
      for b in 0usize..256usize {
        let cnt: u64 = hist[b] as u64
        total_sum = total_sum + b as u64 * cnt
        if b >= 200usize {
          bright = bright + cnt
        }
        cum = cum + cnt
        if !found && cum >= (n / 2usize) as u64 {
          median_bin = b as u64
          found = true
        }
      }
      let t1: u64 = now_ns()
      if r >= warmup {
        times[r - warmup] = (t1 - t0) as f64 / 1000000.0
      }
      if r + 1usize == warmup + reps {
        let mut h: u64 = 0xcbf29ce484222325u64
        for b in 0usize..256usize {
          h = fnv1a_u64(h, hist[b] as u64)
        }
        h = fnv1a_u64(h, total_sum)
        h = fnv1a_u64(h, bright)
        h = fnv1a_u64(h, median_bin)
        let mut idx: usize = 0usize
        while idx < n {
          h = fnv1a_u64(h, out[idx] as u64)
          idx = idx + 1021usize
        }
        chk = h
      }
    }
    sort_f64(times, reps)
    print_str("PHASE_RESULT r2_1t")
    print_f64(times[reps / 2usize])
    print_f64(times[0usize])
    print_f64(times[reps - 1usize])
    print_i64((chk >> 32u64 & 0xffffffffu64) as i64)
    print_i64((chk & 0xffffffffu64) as i64)
    print_i64(reps as i64)
  }
  0i32
}
