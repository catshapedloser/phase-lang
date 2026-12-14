// Auto-migrated from Python (`legacy_pipeline.py`) by `phasec migrate`

fn __py_floordiv(a: i64, b: i64) -> i64 {
  let q: i64 = a / b
  let r: i64 = a % b
  if r != 0i64 && ((r < 0i64) != (b < 0i64)) {
    q - 1i64
  } else {
    q
  }
}

#orig_sym("stencil_row_at")
pub fn stencil_row_at(img: &[f64], stride: i64, row: i64) -> f64 {
  let mut n: i64 = (img.len as i64)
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
    let mut gx: f64 = (p02 + 2.0 * p12 + p22) - (p00 + 2.0 * p10 + p20)
    let mut gy: f64 = (p20 + 2.0 * p21 + p22) - (p00 + 2.0 * p01 + p02)
    let mut agx: f64 = (if gx < 0.0 { -gx } else { gx })
    let mut agy: f64 = (if gy < 0.0 { -gy } else { gy })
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
  let mut n: i64 = (img.len as i64)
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
    let mut av: f64 = (if v < 0.0 { -v } else { v })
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

