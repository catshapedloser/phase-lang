// Phase v2.5B Flagship Demo 6B — Native 4K (4096x4096) Migrated Stencil + Histogram Pipeline
// Embeds and executes the EXACT auto-migrated `stencil_row_at` and `histogram_row_at` functions
// produced by `phasec migrate legacy_pipeline.py -o migrated_pipeline.ph --lossless --verify-equiv`
// (`#orig_sym` intact, ZERO manual kernel rewrites!) in both 1T (`-O3`) and 15-core `par for`.
fn __py_floordiv(a: i64, b: i64) -> i64 {
  let q: i64 = a / b
  let r: i64 = a % b
  if r != 0i64 && (r < 0i64) != (b < 0i64) {
    q - 1i64
  } else {
    q
  }
}

#orig_sym("stencil_row_at")
pub fn stencil_row_at(img: &[f64], stride: i64, row: i64) -> f64 {
  let mut n: i64 = img.len as i64
  if n < 9 {
    let mut acc_small: f64 = 0.0
    for i in 0i64..n {
      acc_small += img[i] * img[i]
    }
    return acc_small
  }
  let mut w: i64 = stride
  if w < 3 || w * 3 > n {
    w = __py_floordiv(n, 3)
  }
  let mut rows: i64 = __py_floordiv(n, w)
  let mut y: i64 = row
  if y < 1 || y >= rows - 1 {
    y = 1
  }
  let mut r0: i64 = (y - 1) * w
  let mut r1: i64 = y * w
  let mut r2: i64 = (y + 1) * w
  let mut edge_energy: f64 = 0.0
  let mut bright_weighted: f64 = 0.0
  for x in 1..w - 1 {
    let mut p00: f64 = img[r0 + x - 1]
    let mut p01: f64 = img[r0 + x]
    let mut p02: f64 = img[r0 + x + 1]
    let mut p10: f64 = img[r1 + x - 1]
    let mut p11: f64 = img[r1 + x]
    let mut p12: f64 = img[r1 + x + 1]
    let mut p20: f64 = img[r2 + x - 1]
    let mut p21: f64 = img[r2 + x]
    let mut p22: f64 = img[r2 + x + 1]
    let mut blur: f64 = (p00 + 2.0 * p01 + p02 + 2.0 * p10 + 4.0 * p11 + 2.0 * p12 + p20 + 2.0 * p21 + p22) * 0.0625
    let mut gx: f64 = p02 + 2.0 * p12 + p22 - (p00 + 2.0 * p10 + p20)
    let mut gy: f64 = p20 + 2.0 * p21 + p22 - (p00 + 2.0 * p01 + p02)
    let mut agx: f64 = if gx < 0.0 {
      -gx
    } else {
      gx
    }
    let mut agy: f64 = if gy < 0.0 {
      -gy
    } else {
      gy
    }
    let mut out_px: f64 = blur + (agx + agy) * 0.125
    edge_energy += out_px
    if out_px > 0.75 {
      bright_weighted += out_px * 1.5
    }
  }
  return edge_energy + bright_weighted
}

#orig_sym("histogram_row_at")
pub fn histogram_row_at(img: &[f64], stride: i64, row: i64) -> f64 {
  let mut n: i64 = img.len as i64
  if n < 1 {
    return 0.0
  }
  let mut w: i64 = stride
  if w < 1 || w > n {
    w = n
  }
  let mut rows: i64 = __py_floordiv(n, w)
  let mut y: i64 = row
  if y < 0 || y >= rows {
    y = 0
  }
  let mut r1: i64 = y * w
  let mut b0: f64 = 0.0
  let mut b1: f64 = 0.0
  let mut b2: f64 = 0.0
  let mut b3: f64 = 0.0
  for x in 0i64..w {
    let mut v: f64 = img[r1 + x]
    let mut av: f64 = if v < 0.0 {
      -v
    } else {
      v
    }
    if av < 0.25 {
      b0 += 1.0
    } else if av < 0.5 {
      b1 += 1.0
    } else if av < 0.75 {
      b2 += 1.0
    } else {
      b3 += 1.0
    }
  }
  return b0 * 0.125 + b1 * 0.375 + b2 * 0.625 + b3 * 0.875
}

fn mix32(x0: u32) -> u32 {
  let mut x: u32 = x0 ^ x0 >> 16u32
  x = wrapping_mul(x, 0x7feb352du32)
  x = x ^ x >> 15u32
  x = wrapping_mul(x, 0x846ca68bu32)
  x ^ x >> 16u32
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
fn run_4k_1t(img: &[f64], row_scores: &mut [f64])
  requires img.len == 16777216usize
  requires row_scores.len == 4096usize
{
  for y in 0usize..4096usize {
    let hs: f64 = histogram_row_at(img, 4096i64, y as i64)
    let ss: f64 = if y >= 1usize && y < 4095usize {
      stencil_row_at(img, 4096i64, y as i64)
    } else {
      0.0
    }
    row_scores[y] = ss + hs
  }
}

#simd
#tile(15)
fn run_4k_par(img: &[f64], row_scores: &mut [f64])
  requires img.len == 16777216usize
  requires row_scores.len == 4096usize
{
  par for y in 0usize..4096usize {
    let hs: f64 = histogram_row_at(img, 4096i64, y as i64)
    let ss: f64 = if y >= 1usize && y < 4095usize {
      stencil_row_at(img, 4096i64, y as i64)
    } else {
      0.0
    }
    row_scores[y] = ss + hs
  }
}

pub fn main() -> i32 {
  let n: usize = 16777216usize
  let h: usize = 4096usize
  let warmup: usize = 2usize
  let reps: usize = 7usize
  region mem {
    let mut img = alloc<f64>(n) in mem
    let mut row_scores = alloc<f64>(h) in mem
    let mut t1_arr = alloc<f64>(reps) in mem
    let mut tp_arr = alloc<f64>(reps) in mem
    par for i in 0usize..n {
      let m: u32 = mix32(wrapping_add(i as u32, 0x51a7u32))
      img[i] = (m >> 16u32 & 1023u32) as f64 * (1.0 / 1024.0)
    }
    let mut total_1t: f64 = 0.0
    for r in 0usize..warmup + reps {
      let t0: u64 = now_ns()
      run_4k_1t(img, row_scores)
      let mut acc: f64 = 0.0
      for y in 0usize..h {
        acc = acc + row_scores[y]
      }
      let t1: u64 = now_ns()
      if r >= warmup {
        t1_arr[r - warmup] = (t1 - t0) as f64 / 1000000.0
      }
      total_1t = acc
    }
    let mut total_par: f64 = 0.0
    for r in 0usize..warmup + reps {
      let t0: u64 = now_ns()
      run_4k_par(img, row_scores)
      let mut acc: f64 = 0.0
      for y in 0usize..h {
        acc = acc + row_scores[y]
      }
      let t1: u64 = now_ns()
      if r >= warmup {
        tp_arr[r - warmup] = (t1 - t0) as f64 / 1000000.0
      }
      total_par = acc
    }
    sort_f64(t1_arr, reps)
    sort_f64(tp_arr, reps)
    print_str("PHASE_1T_MS")
    print_f64(t1_arr[reps / 2usize])
    print_str("PHASE_1T_TOTAL")
    print_f64(total_1t)
    print_str("PHASE_PAR_MS")
    print_f64(tp_arr[reps / 2usize])
    print_str("PHASE_PAR_TOTAL")
    print_f64(total_par)
  }
  0i32
}
