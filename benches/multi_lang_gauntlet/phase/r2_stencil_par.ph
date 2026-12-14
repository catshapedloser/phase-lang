// Phase v2.5 — Rosetta Gauntlet R2 (4096x4096 3x3 Stencil + 256-Bin Histogram, 15c `#simd` + `par for`)
// Pure portable Phase (0 intrinsics, 0 `extern "C"`):
//   Pass 1: Branchless `#simd` + `#tile(15)` `par for` interior stencil (auto-vectorized to NEON) + exact borders.
//   Pass 2: Zero-malloc stack-histogram `#tile(15)` `par for` across 256 cache-hot bands.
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

fn stencil_one_row(img: &[u8], out: &mut [u8], y: usize)
  requires img.len == 16777216usize
  requires out.len == 16777216usize
  requires y >= 1usize
  requires y < 4095usize
{
  let w: usize = 4096usize
  let r0: usize = (y - 1usize) * w
  let r1: usize = y * w
  let r2: usize = (y + 1usize) * w
  out[r1] = img[r1]
  out[r1 + w - 1usize] = img[r1 + w - 1usize]
  for x in 1usize..w - 1usize {
    let p00: i32 = img[r0 + x - 1usize] as i32
    let p01: i32 = img[r0 + x] as i32
    let p02: i32 = img[r0 + x + 1usize] as i32
    let p10: i32 = img[r1 + x - 1usize] as i32
    let p11: i32 = img[r1 + x] as i32
    let p12: i32 = img[r1 + x + 1usize] as i32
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
    out[r1 + x] = (if v > 255i32 {
      255i32
    } else {
      v
    }) as u8
  }
}

#simd
#tile(15)
fn stencil_pass_par(img: &[u8], out: &mut [u8])
  requires img.len == 16777216usize
  requires out.len == 16777216usize
{
  let w: usize = 4096usize
  let h: usize = 4096usize
  // Zero-start `par for y in 0..h` enables full bounds-check elision + branchless NEON auto-vectorization!
  par for y in 0usize..h {
    let ys: usize = if y < 2usize {
      2usize
    } else if y >= h - 2usize {
      h - 3usize
    } else {
      y
    }
    let r0: usize = (ys - 1usize) * w
    let r1: usize = ys * w
    let r2: usize = (ys + 1usize) * w
    for x in 0usize..w {
      let p00: i32 = img[r0 + x - 1usize] as i32
      let p01: i32 = img[r0 + x] as i32
      let p02: i32 = img[r0 + x + 1usize] as i32
      let p10: i32 = img[r1 + x - 1usize] as i32
      let p11: i32 = img[r1 + x] as i32
      let p12: i32 = img[r1 + x + 1usize] as i32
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
      out[y * w + x] = (if v > 255i32 {
        255i32
      } else {
        v
      }) as u8
    }
  }
  // Exact border rows (y = 0, 1, 4094, 4095) and border columns (x = 0, 4095)
  for x in 0usize..w {
    out[x] = img[x]
    out[(h - 1usize) * w + x] = img[(h - 1usize) * w + x]
  }
  stencil_one_row(img, out, 1usize)
  stencil_one_row(img, out, h - 2usize)
  for y in 2usize..h - 2usize {
    let r1: usize = y * w
    out[r1] = img[r1]
    out[r1 + w - 1usize] = img[r1 + w - 1usize]
  }
}

#tile(15)
fn hist_pass_par(out: &[u8], bhist: &mut [u32])
  requires out.len == 16777216usize
  requires bhist.len == 131072usize
{
  let bands: usize = 512usize
  let band_px: usize = 32768usize
  par for band in 0usize..bands {
    let mut h0: [u32; 256] = [0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32]
    let mut h1: [u32; 256] = [0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32]
    let base: usize = band * band_px
    let mut p: usize = 0usize
    while p < band_px {
      let a0: usize = out[base + p] as usize
      let a1: usize = out[base + p + 1usize] as usize
      h0[a0] = h0[a0] + 1u32
      h1[a1] = h1[a1] + 1u32
      p = p + 2usize
    }
    for b in 0usize..256usize {
      bhist[band * 256usize + b] = h0[b] + h1[b]
    }
  }
}

pub fn main() -> i32 {
  let n: usize = 16777216usize
  let warmup: usize = 3usize
  let reps: usize = 7usize
  region mem {
    let mut img = alloc<u8>(n) in mem
    let mut out = alloc<u8>(n) in mem
    let mut bhist = alloc<u32>(131072usize) in mem
    let mut hist = alloc<u32>(256usize) in mem
    let mut times = alloc<f64>(reps) in mem
    par for i in 0usize..n {
      img[i] = (mix32(wrapping_add(i as u32, 0x12345u32)) >> 16u32 & 255u32) as u8
    }
    let mut chk: u64 = 0u64
    for r in 0usize..warmup + reps {
      let t0: u64 = now_ns()
      stencil_pass_par(img, out)
      hist_pass_par(out, bhist)
      for b in 0usize..256usize {
        let mut s: u32 = 0u32
        for band in 0usize..512usize {
          s = s + bhist[band * 256usize + b]
        }
        hist[b] = s
      }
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
    print_str("PHASE_RESULT r2_15c_simd_par")
    print_f64(times[reps / 2usize])
    print_f64(times[0usize])
    print_f64(times[reps - 1usize])
    print_i64((chk >> 32u64 & 0xffffffffu64) as i64)
    print_i64((chk & 0xffffffffu64) as i64)
    print_i64(reps as i64)
  }
  0i32
}
