// PhaseDrift 3D v2 — Tasteful Masterpiece Edition (OutRun x Initial D x Art of Rally)
// 100% Pure Native Phase (.ph) — ZERO extern "C", ZERO Python/PyTorch!
fn abs_f64(x: f64) -> f64 {
  if x < 0.0f64 {
    -x
  } else {
    x
  }
}

fn min_f64(a: f64, b: f64) -> f64 {
  if a < b {
    a
  } else {
    b
  }
}

fn max_f64(a: f64, b: f64) -> f64 {
  if a > b {
    a
  } else {
    b
  }
}

fn clamp_u8(x: f64) -> u8 {
  if x <= 0.0f64 {
    0u8
  } else if x >= 255.0f64 {
    255u8
  } else {
    x as u8
  }
}

fn glyph_row_5x7(ch: u8, r: usize) -> usize {
  if ch == 65u8 {
    if r == 0usize {
      14usize
    } else if r == 3usize {
      31usize
    } else {
      17usize
    }
  } else if ch == 66u8 {
    if r == 0usize || r == 3usize || r == 6usize {
      30usize
    } else {
      17usize
    }
  } else if ch == 67u8 {
    if r == 0usize || r == 6usize {
      14usize
    } else if r == 1usize || r == 5usize {
      17usize
    } else {
      16usize
    }
  } else if ch == 68u8 {
    if r == 0usize || r == 6usize {
      30usize
    } else {
      17usize
    }
  } else if ch == 69u8 {
    if r == 0usize || r == 3usize || r == 6usize {
      31usize
    } else {
      16usize
    }
  } else if ch == 70u8 {
    if r == 0usize || r == 3usize {
      31usize
    } else {
      16usize
    }
  } else if ch == 71u8 {
    if r == 0usize || r == 6usize {
      14usize
    } else if r == 3usize {
      23usize
    } else if r == 4usize || r == 5usize {
      17usize
    } else {
      16usize
    }
  } else if ch == 72u8 {
    if r == 3usize {
      31usize
    } else {
      17usize
    }
  } else if ch == 73u8 {
    if r == 0usize || r == 6usize {
      14usize
    } else {
      4usize
    }
  } else if ch == 74u8 {
    if r == 6usize {
      14usize
    } else if r == 5usize {
      17usize
    } else {
      1usize
    }
  } else if ch == 75u8 {
    if r == 0usize || r == 6usize {
      17usize
    } else if r == 1usize || r == 5usize {
      18usize
    } else if r == 2usize || r == 4usize {
      20usize
    } else {
      24usize
    }
  } else if ch == 76u8 {
    if r == 6usize {
      31usize
    } else {
      16usize
    }
  } else if ch == 77u8 {
    if r == 1usize {
      27usize
    } else if r == 2usize {
      21usize
    } else {
      17usize
    }
  } else if ch == 78u8 {
    if r == 1usize {
      25usize
    } else if r == 2usize {
      21usize
    } else if r == 3usize {
      19usize
    } else {
      17usize
    }
  } else if ch == 79u8 {
    if r == 0usize || r == 6usize {
      14usize
    } else {
      17usize
    }
  } else if ch == 80u8 {
    if r == 0usize || r == 3usize {
      30usize
    } else if r == 1usize || r == 2usize {
      17usize
    } else {
      16usize
    }
  } else if ch == 81u8 {
    if r == 0usize {
      14usize
    } else if r == 5usize {
      18usize
    } else if r == 6usize {
      13usize
    } else {
      17usize
    }
  } else if ch == 82u8 {
    if r == 0usize || r == 3usize {
      30usize
    } else if r == 4usize {
      20usize
    } else if r == 5usize {
      18usize
    } else {
      17usize
    }
  } else if ch == 83u8 {
    if r == 0usize || r == 3usize || r == 6usize {
      14usize
    } else if r < 3usize {
      16usize
    } else {
      1usize
    }
  } else if ch == 84u8 {
    if r == 0usize {
      31usize
    } else {
      4usize
    }
  } else if ch == 85u8 {
    if r == 6usize {
      14usize
    } else {
      17usize
    }
  } else if ch == 86u8 {
    if r < 4usize {
      17usize
    } else if r == 4usize || r == 5usize {
      10usize
    } else {
      4usize
    }
  } else if ch == 87u8 {
    if r == 4usize {
      21usize
    } else if r == 5usize {
      27usize
    } else {
      17usize
    }
  } else if ch == 88u8 {
    if r == 0usize || r == 1usize || r == 5usize || r == 6usize {
      17usize
    } else if r == 3usize {
      4usize
    } else {
      10usize
    }
  } else if ch == 89u8 {
    if r < 2usize {
      17usize
    } else if r == 2usize {
      10usize
    } else {
      4usize
    }
  } else if ch == 90u8 {
    if r == 0usize || r == 6usize {
      31usize
    } else if r == 1usize {
      2usize
    } else if r == 2usize {
      4usize
    } else if r == 3usize {
      8usize
    } else {
      16usize
    }
  } else if ch == 58u8 {
    if r == 2usize || r == 4usize {
      4usize
    } else {
      0usize
    }
  } else if ch == 46u8 {
    if r == 6usize {
      4usize
    } else {
      0usize
    }
  } else if ch == 45u8 {
    if r == 3usize {
      14usize
    } else {
      0usize
    }
  } else if ch == 43u8 {
    if r == 3usize {
      14usize
    } else if r == 2usize || r == 4usize {
      4usize
    } else {
      0usize
    }
  } else if ch == 47u8 {
    if r == 1usize {
      2usize
    } else if r == 2usize || r == 3usize {
      4usize
    } else if r == 4usize {
      8usize
    } else if r == 5usize {
      16usize
    } else {
      0usize
    }
  } else if ch == 62u8 {
    if r == 1usize {
      8usize
    } else if r == 2usize {
      4usize
    } else if r == 3usize {
      2usize
    } else if r == 4usize {
      4usize
    } else if r == 5usize {
      8usize
    } else {
      0usize
    }
  } else if ch == 40u8 {
    if r == 0usize || r == 6usize {
      2usize
    } else if r == 1usize || r == 5usize {
      4usize
    } else {
      8usize
    }
  } else if ch == 41u8 {
    if r == 0usize || r == 6usize {
      8usize
    } else if r == 1usize || r == 5usize {
      4usize
    } else {
      2usize
    }
  } else if ch == 91u8 {
    if r == 0usize || r == 6usize {
      14usize
    } else {
      8usize
    }
  } else if ch == 93u8 {
    if r == 0usize || r == 6usize {
      14usize
    } else {
      2usize
    }
  } else if ch >= 48u8 && ch <= 57u8 {
    let d: usize = (ch - 48u8) as usize
    if d == 0usize {
      if r == 0usize || r == 6usize {
        14usize
      } else {
        17usize
      }
    } else if d == 1usize {
      if r == 0usize {
        4usize
      } else if r == 1usize {
        12usize
      } else if r == 6usize {
        14usize
      } else {
        4usize
      }
    } else if d == 2usize {
      if r == 0usize || r == 3usize || r == 6usize {
        14usize
      } else if r < 3usize {
        1usize
      } else {
        16usize
      }
    } else if d == 3usize {
      if r == 0usize || r == 3usize || r == 6usize {
        30usize
      } else {
        1usize
      }
    } else if d == 4usize {
      if r == 3usize {
        31usize
      } else if r < 3usize {
        17usize
      } else {
        1usize
      }
    } else if d == 5usize {
      if r == 0usize || r == 3usize || r == 6usize {
        31usize
      } else if r < 3usize {
        16usize
      } else {
        1usize
      }
    } else if d == 6usize {
      if r == 0usize || r == 3usize || r == 6usize {
        14usize
      } else if r < 3usize {
        16usize
      } else {
        17usize
      }
    } else if d == 7usize {
      if r == 0usize {
        31usize
      } else if r == 1usize {
        2usize
      } else {
        4usize
      }
    } else if d == 8usize {
      if r == 0usize || r == 3usize || r == 6usize {
        14usize
      } else {
        17usize
      }
    } else {
      if r == 0usize || r == 3usize || r == 6usize {
        14usize
      } else if r < 3usize {
        17usize
      } else {
        1usize
      }
    }
  } else {
    0usize
  }
}

fn draw_char(rgb: &mut [u8], w: usize, h: usize, x0: usize, y0: usize, ch: u8, sc: usize, r_c: u8, g_c: u8, b_c: u8) {
  for r in 0usize..7usize {
    let bits: usize = glyph_row_5x7(ch, r)
    for c in 0usize..5usize {
      if bits >> 4usize - c & 1usize != 0usize {
        for dy in 0usize..sc {
          for dx in 0usize..sc {
            let px: usize = x0 + c * sc + dx
            let py: usize = y0 + r * sc + dy
            if px < w && py < h {
              let i: usize = (py * w + px) * 3usize
              rgb[i] = r_c
              rgb[i + 1usize] = g_c
              rgb[i + 2usize] = b_c
            }
          }
        }
      }
    }
  }
}

fn draw_text(rgb: &mut [u8], w: usize, h: usize, x0: usize, y0: usize, s: &[u8], len: usize, sc: usize, r_c: u8, g_c: u8, b_c: u8) {
  for i in 0usize..len {
    draw_char(rgb, w, h, x0 + i * 6usize * sc, y0, s[i], sc, r_c, g_c, b_c)
  }
}

fn draw_num(rgb: &mut [u8], w: usize, h: usize, x0: usize, y0: usize, val: usize, sc: usize, r_c: u8, g_c: u8, b_c: u8) {
  let mut v: usize = val
  let mut n: usize = 0usize
  let mut buf = [48u8, 48u8, 48u8, 48u8, 48u8, 48u8, 48u8, 48u8]
  if v == 0usize {
    draw_char(rgb, w, h, x0, y0, 48u8, sc, r_c, g_c, b_c)
    return ()
  }
  while v > 0usize && n < 8usize {
    buf[n] = (48usize + v % 10usize) as u8
    v = v / 10usize
    n = n + 1usize
  }
  for i in 0usize..n {
    draw_char(rgb, w, h, x0 + i * 6usize * sc, y0, buf[n - 1usize - i], sc, r_c, g_c, b_c)
  }
}

fn fill_rect(rgb: &mut [u8], w: usize, h: usize, x0: usize, y0: usize, rw: usize, rh: usize, r_c: u8, g_c: u8, b_c: u8) {
  for dy in 0usize..rh {
    let py: usize = y0 + dy
    if py < h {
      for dx in 0usize..rw {
        let px: usize = x0 + dx
        if px < w {
          let i: usize = (py * w + px) * 3usize
          rgb[i] = r_c
          rgb[i + 1usize] = g_c
          rgb[i + 2usize] = b_c
        }
      }
    }
  }
}

fn blend_rect(rgb: &mut [u8], w: usize, h: usize, x0: usize, y0: usize, rw: usize, rh: usize, r_c: f64, g_c: f64, b_c: f64, alpha: f64) {
  let inv_a: f64 = 1.0f64 - alpha
  for dy in 0usize..rh {
    let py: usize = y0 + dy
    if py < h {
      for dx in 0usize..rw {
        let px: usize = x0 + dx
        if px < w {
          let i: usize = (py * w + px) * 3usize
          rgb[i] = clamp_u8(rgb[i] as f64 * inv_a + r_c * alpha)
          rgb[i + 1usize] = clamp_u8(rgb[i + 1usize] as f64 * inv_a + g_c * alpha)
          rgb[i + 2usize] = clamp_u8(rgb[i + 2usize] as f64 * inv_a + b_c * alpha)
        }
      }
    }
  }
}

fn draw_disc(rgb: &mut [u8], w: usize, h: usize, cx: i64, cy: i64, rad: i64, r_c: f64, g_c: f64, b_c: f64, alpha: f64) {
  let r2: i64 = rad * rad
  let x0: i64 = if cx - rad < 0i64 {
    0i64
  } else {
    cx - rad
  }
  let x1: i64 = if cx + rad >= w as i64 {
    w as i64 - 1i64
  } else {
    cx + rad
  }
  let y0: i64 = if cy - rad < 0i64 {
    0i64
  } else {
    cy - rad
  }
  let y1: i64 = if cy + rad >= h as i64 {
    h as i64 - 1i64
  } else {
    cy + rad
  }
  let mut py: i64 = y0
  while py <= y1 {
    let mut px: i64 = x0
    while px <= x1 {
      let dx: i64 = px - cx
      let dy: i64 = py - cy
      let d2: i64 = dx * dx + dy * dy
      if d2 <= r2 {
        let fall: f64 = alpha * (1.0f64 - d2 as f64 / (r2 as f64 + 1.0f64))
        let i: usize = (py as usize * w + px as usize) * 3usize
        rgb[i] = clamp_u8(rgb[i] as f64 * (1.0f64 - fall) + r_c * fall)
        rgb[i + 1usize] = clamp_u8(rgb[i + 1usize] as f64 * (1.0f64 - fall) + g_c * fall)
        rgb[i + 2usize] = clamp_u8(rgb[i + 2usize] as f64 * (1.0f64 - fall) + b_c * fall)
      }
      px = px + 1i64
    }
    py = py + 1i64
  }
}

fn draw_ring_add(rgb: &mut [u8], w: usize, h: usize, cx: i64, cy: i64, r_in: i64, r_out: i64, r_c: f64, g_c: f64, b_c: f64, alpha: f64) {
  let ri2: i64 = r_in * r_in
  let ro2: i64 = r_out * r_out
  let x0: i64 = if cx - r_out < 0i64 {
    0i64
  } else {
    cx - r_out
  }
  let x1: i64 = if cx + r_out >= w as i64 {
    w as i64 - 1i64
  } else {
    cx + r_out
  }
  let y0: i64 = if cy - r_out < 0i64 {
    0i64
  } else {
    cy - r_out
  }
  let y1: i64 = if cy + r_out >= h as i64 {
    h as i64 - 1i64
  } else {
    cy + r_out
  }
  let mut py: i64 = y0
  while py <= y1 {
    let mut px: i64 = x0
    while px <= x1 {
      let dx: i64 = px - cx
      let dy: i64 = py - cy
      let d2: i64 = dx * dx + dy * dy
      if d2 >= ri2 && d2 <= ro2 {
        let i: usize = (py as usize * w + px as usize) * 3usize
        rgb[i] = clamp_u8(rgb[i] as f64 + r_c * alpha)
        rgb[i + 1usize] = clamp_u8(rgb[i + 1usize] as f64 + g_c * alpha)
        rgb[i + 2usize] = clamp_u8(rgb[i + 2usize] as f64 + b_c * alpha)
      }
      px = px + 1i64
    }
    py = py + 1i64
  }
}

fn raster_tri_z(rgb: &mut [u8], zbuf: &mut [f32], w: usize, h: usize, x0: f64, y0: f64, z0: f64, x1: f64, y1: f64, z1: f64, x2: f64, y2: f64, z2: f64, rc: u8, gc: u8, bc: u8, blend_a: f64) {
  if z0 <= 0.35f64 || z1 <= 0.35f64 || z2 <= 0.35f64 {
    return ()
  }
  let area: f64 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
  if abs_f64(area) < 0.4f64 {
    return ()
  }
  let inv_a: f64 = 1.0f64 / area
  let min_x: i64 = max_f64(0.0f64, min_f64(x0, min_f64(x1, x2))) as i64
  let max_x: i64 = min_f64((w - 1usize) as f64, max_f64(x0, max_f64(x1, x2))) as i64
  let min_y: i64 = max_f64(0.0f64, min_f64(y0, min_f64(y1, y2))) as i64
  let max_y: i64 = min_f64((h - 1usize) as f64, max_f64(y0, max_f64(y1, y2))) as i64
  let mut py: i64 = min_y
  while py <= max_y {
    let fy: f64 = py as f64 + 0.5f64
    let mut px: i64 = min_x
    while px <= max_x {
      let fx: f64 = px as f64 + 0.5f64
      let w0: f64 = ((x1 - fx) * (y2 - fy) - (y1 - fy) * (x2 - fx)) * inv_a
      let w1: f64 = ((x2 - fx) * (y0 - fy) - (y2 - fy) * (x0 - fx)) * inv_a
      let w2: f64 = 1.0f64 - w0 - w1
      if w0 >= 0.0f64 && w1 >= 0.0f64 && w2 >= 0.0f64 {
        let z: f32 = (w0 * z0 + w1 * z1 + w2 * z2) as f32
        let pi: usize = py as usize * w + px as usize
        if z < zbuf[pi] {
          let ci: usize = pi * 3usize
          if blend_a >= 0.99f64 {
            zbuf[pi] = z
            rgb[ci] = rc
            rgb[ci + 1usize] = gc
            rgb[ci + 2usize] = bc
          } else {
            let inv_b: f64 = 1.0f64 - blend_a
            rgb[ci] = clamp_u8(rgb[ci] as f64 * inv_b + rc as f64 * blend_a)
            rgb[ci + 1usize] = clamp_u8(rgb[ci + 1usize] as f64 * inv_b + gc as f64 * blend_a)
            rgb[ci + 2usize] = clamp_u8(rgb[ci + 2usize] as f64 * inv_b + bc as f64 * blend_a)
          }
        }
      }
      px = px + 1i64
    }
    py = py + 1i64
  }
}

fn draw_quad_3d(rgb: &mut [u8], zbuf: &mut [f32], w: usize, h: usize, cam_x: f64, cam_y: f64, cam_z: f64, cam_cy: f64, cam_sy: f64, cam_roll: f64, ax: f64, ay: f64, az: f64, bx: f64, by: f64, bz: f64, cx: f64, cy: f64, cz: f64, dx: f64, dy: f64, dz: f64, rc: u8, gc: u8, bc: u8, blend_a: f64) {
  let focal: f64 = 790.0f64
  let cr: f64 = cos(cam_roll)
  let sr: f64 = sin(cam_roll)
  let dax: f64 = ax - cam_x
  let daz: f64 = az - cam_z
  let z0: f64 = -dax * cam_sy + daz * cam_cy
  let x0_u: f64 = dax * cam_cy + daz * cam_sy
  let y0_u: f64 = ay - cam_y
  let x0_c: f64 = x0_u * cr - y0_u * sr
  let y0_c: f64 = x0_u * sr + y0_u * cr
  let dbx: f64 = bx - cam_x
  let dbz: f64 = bz - cam_z
  let z1: f64 = -dbx * cam_sy + dbz * cam_cy
  let x1_u: f64 = dbx * cam_cy + dbz * cam_sy
  let y1_u: f64 = by - cam_y
  let x1_c: f64 = x1_u * cr - y1_u * sr
  let y1_c: f64 = x1_u * sr + y1_u * cr
  let dcx: f64 = cx - cam_x
  let dcz: f64 = cz - cam_z
  let z2: f64 = -dcx * cam_sy + dcz * cam_cy
  let x2_u: f64 = dcx * cam_cy + dcz * cam_sy
  let y2_u: f64 = cy - cam_y
  let x2_c: f64 = x2_u * cr - y2_u * sr
  let y2_c: f64 = x2_u * sr + y2_u * cr
  let ddx: f64 = dx - cam_x
  let ddz: f64 = dz - cam_z
  let z3: f64 = -ddx * cam_sy + ddz * cam_cy
  let x3_u: f64 = ddx * cam_cy + ddz * cam_sy
  let y3_u: f64 = dy - cam_y
  let x3_c: f64 = x3_u * cr - y3_u * sr
  let y3_c: f64 = x3_u * sr + y3_u * cr
  if z0 <= 0.45f64 || z1 <= 0.45f64 || z2 <= 0.45f64 || z3 <= 0.45f64 {
    return ()
  }
  let sx0: f64 = 640.0f64 + x0_c * focal / z0
  let sy0: f64 = 340.0f64 - y0_c * focal / z0
  let sx1: f64 = 640.0f64 + x1_c * focal / z1
  let sy1: f64 = 340.0f64 - y1_c * focal / z1
  let sx2: f64 = 640.0f64 + x2_c * focal / z2
  let sy2: f64 = 340.0f64 - y2_c * focal / z2
  let sx3: f64 = 640.0f64 + x3_c * focal / z3
  let sy3: f64 = 340.0f64 - y3_c * focal / z3
  raster_tri_z(rgb, zbuf, w, h, sx0, sy0, z0, sx1, sy1, z1, sx2, sy2, z2, rc, gc, bc, blend_a)
  raster_tri_z(rgb, zbuf, w, h, sx0, sy0, z0, sx2, sy2, z2, sx3, sy3, z3, rc, gc, bc, blend_a)
}

// Tapered/Chamfered 3D Wedge for sculpted automotive bodywork & greenhouse
fn draw_tapered_box_3d(rgb: &mut [u8], zbuf: &mut [f32], w: usize, h: usize, cam_x: f64, cam_y: f64, cam_z: f64, cam_cy: f64, cam_sy: f64, cam_roll: f64, ox: f64, oy: f64, oz: f64, yaw: f64, bx0: f64, bx1: f64, tx0: f64, tx1: f64, ly0: f64, ly1: f64, bz0: f64, bz1: f64, tz0: f64, tz1: f64, br: f64, bg: f64, bb: f64, blend_a: f64) {
  let cy: f64 = cos(yaw)
  let sy: f64 = sin(yaw)
  let b00x: f64 = ox + bx0 * cy + bz0 * sy
  let b00z: f64 = oz - bx0 * sy + bz0 * cy
  let b10x: f64 = ox + bx1 * cy + bz0 * sy
  let b10z: f64 = oz - bx1 * sy + bz0 * cy
  let b11x: f64 = ox + bx1 * cy + bz1 * sy
  let b11z: f64 = oz - bx1 * sy + bz1 * cy
  let b01x: f64 = ox + bx0 * cy + bz1 * sy
  let b01z: f64 = oz - bx0 * sy + bz1 * cy
  let t00x: f64 = ox + tx0 * cy + tz0 * sy
  let t00z: f64 = oz - tx0 * sy + tz0 * cy
  let t10x: f64 = ox + tx1 * cy + tz0 * sy
  let t10z: f64 = oz - tx1 * sy + tz0 * cy
  let t11x: f64 = ox + tx1 * cy + tz1 * sy
  let t11z: f64 = oz - tx1 * sy + tz1 * cy
  let t01x: f64 = ox + tx0 * cy + tz1 * sy
  let t01z: f64 = oz - tx0 * sy + tz1 * cy
  let y_lo: f64 = oy + ly0
  let y_hi: f64 = oy + ly1
  // Top face (sky specular + Fresnel)
  draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, t00x, y_hi, t00z, t10x, y_hi, t10z, t11x, y_hi, t11z, t01x, y_hi, t01z, clamp_u8(br * 1.18f64), clamp_u8(bg * 1.18f64), clamp_u8(bb * 1.18f64), blend_a)
  // Rear slope
  draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, b00x, y_lo, b00z, b10x, y_lo, b10z, t10x, y_hi, t10z, t00x, y_hi, t00z, clamp_u8(br * 0.85f64), clamp_u8(bg * 0.85f64), clamp_u8(bb * 0.85f64), blend_a)
  // Front slope
  draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, b01x, y_lo, b01z, b11x, y_lo, b11z, t11x, y_hi, t11z, t01x, y_hi, t01z, clamp_u8(br * 0.96f64), clamp_u8(bg * 0.96f64), clamp_u8(bb * 0.96f64), blend_a)
  // Left & Right sculpted flanks
  draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, b00x, y_lo, b00z, b01x, y_lo, b01z, t01x, y_hi, t01z, t00x, y_hi, t00z, clamp_u8(br * 0.72f64), clamp_u8(bg * 0.72f64), clamp_u8(bb * 0.72f64), blend_a)
  draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, b10x, y_lo, b10z, b11x, y_lo, b11z, t11x, y_hi, t11z, t10x, y_hi, t10z, clamp_u8(br * 0.64f64), clamp_u8(bg * 0.64f64), clamp_u8(bb * 0.64f64), blend_a)
}

// Cambered 3D Alloy Wheel + Glowing Brake Rotor
fn draw_cambered_wheel_3d(rgb: &mut [u8], zbuf: &mut [f32], w: usize, h: usize, cam_x: f64, cam_y: f64, cam_z: f64, cam_cy: f64, cam_sy: f64, cam_roll: f64, wx: f64, wy: f64, wz: f64, wyaw: f64, camber_sign: f64, br: f64, bg: f64, bb: f64, blend_a: f64) {
  let c_off: f64 = camber_sign * 0.06f64
  draw_tapered_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, wx, wy, wz, wyaw, -0.21f64, 0.21f64, -0.21f64 + c_off, 0.21f64 + c_off, 0.0f64, 0.64f64, -0.34f64, 0.34f64, -0.31f64, 0.31f64, br, bg, bb, blend_a)
  // Glowing hot brake rotor / alloy rim center
  draw_tapered_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, wx, wy, wz, wyaw, -0.22f64, 0.22f64, -0.22f64 + c_off, 0.22f64 + c_off, 0.16f64, 0.48f64, -0.16f64, 0.16f64, -0.16f64, 0.16f64, 255.0f64, 145.0f64, 55.0f64, blend_a)
}

// Sculpted Fastback Widebody 3D Car (Chamfered Splitter, Raked Hood, Sloped Glass, Twin-Blade GT Wing, OLED Tail-Bar, Nitro Cones)
fn draw_fastback_car_3d(rgb: &mut [u8], zbuf: &mut [f32], w: usize, h: usize, cam_x: f64, cam_y: f64, cam_z: f64, cam_cy: f64, cam_sy: f64, cam_roll: f64, cx: f64, cy_h: f64, cz: f64, yaw: f64, steer: f64, br: f64, bg: f64, bb: f64, is_ghost: bool, frame_i: usize) {
  let c_y: f64 = cos(yaw)
  let s_y: f64 = sin(yaw)
  let ba: f64 = if is_ghost {
    0.55f64
  } else {
    1.0f64
  }
  let wr: f64 = if is_ghost {
    40.0f64
  } else {
    24.0f64
  }
  let wg: f64 = if is_ghost {
    225.0f64
  } else {
    24.0f64
  }
  let wb: f64 = if is_ghost {
    255.0f64
  } else {
    30.0f64
  }
  // 4 Cambered Wheels
  draw_cambered_wheel_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, cx - 1.00f64 * c_y - 1.38f64 * s_y, cy_h, cz + 1.00f64 * s_y - 1.38f64 * c_y, yaw, 1.0f64, wr, wg, wb, ba)
  draw_cambered_wheel_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, cx + 1.00f64 * c_y - 1.38f64 * s_y, cy_h, cz - 1.00f64 * s_y - 1.38f64 * c_y, yaw, -1.0f64, wr, wg, wb, ba)
  draw_cambered_wheel_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, cx - 1.00f64 * c_y + 1.40f64 * s_y, cy_h, cz + 1.00f64 * s_y + 1.40f64 * c_y, yaw + steer, 1.0f64, wr, wg, wb, ba)
  draw_cambered_wheel_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, cx + 1.00f64 * c_y + 1.40f64 * s_y, cy_h, cz - 1.00f64 * s_y + 1.40f64 * c_y, yaw + steer, -1.0f64, wr, wg, wb, ba)
  // Carbon Front Splitter & Rear Diffuser
  draw_tapered_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, cx, cy_h, cz, yaw, -1.10f64, 1.10f64, -1.04f64, 1.04f64, 0.10f64, 0.22f64, -2.28f64, 2.34f64, -2.22f64, 2.26f64, 22.0f64, 26.0f64, 34.0f64, ba)
  // Sculpted Tapered Lower Body + Raked Fastback Beltline
  draw_tapered_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, cx, cy_h, cz, yaw, -1.08f64, 1.08f64, -0.94f64, 0.94f64, 0.22f64, 0.72f64, -2.18f64, 2.22f64, -2.02f64, 2.08f64, br, bg, bb, ba)
  // Flared Widebody Rear & Front Fenders
  draw_tapered_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, cx, cy_h, cz, yaw, -1.17f64, 1.17f64, -1.00f64, 1.00f64, 0.28f64, 0.68f64, -1.88f64, -0.82f64, -1.78f64, -0.90f64, br * 1.08f64, bg * 1.08f64, bb * 1.08f64, ba)
  draw_tapered_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, cx, cy_h, cz, yaw, -1.15f64, 1.15f64, -0.98f64, 0.98f64, 0.28f64, 0.64f64, 0.85f64, 1.88f64, 0.92f64, 1.78f64, br * 1.05f64, bg * 1.05f64, bb * 1.05f64, ba)
  // Sloped Fastback Glass Greenhouse (aerodynamic taper!)
  let gr: f64 = if is_ghost {
    75.0f64
  } else {
    48.0f64
  }
  let gg: f64 = if is_ghost {
    245.0f64
  } else {
    78.0f64
  }
  let gb: f64 = if is_ghost {
    255.0f64
  } else {
    128.0f64
  }
  draw_tapered_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, cx, cy_h, cz, yaw, -0.86f64, 0.86f64, -0.64f64, 0.64f64, 0.72f64, 1.16f64, -1.55f64, 0.88f64, -0.95f64, 0.35f64, gr, gg, gb, ba)
  // Twin-Blade Carbon GT Wing + Swan-Neck Uprights
  draw_tapered_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, cx, cy_h, cz, yaw, -0.58f64, -0.51f64, -0.56f64, -0.50f64, 0.72f64, 1.18f64, -2.02f64, -1.84f64, -2.08f64, -1.88f64, 26.0f64, 28.0f64, 36.0f64, ba)
  draw_tapered_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, cx, cy_h, cz, yaw, 0.51f64, 0.58f64, 0.50f64, 0.56f64, 0.72f64, 1.18f64, -2.02f64, -1.84f64, -2.08f64, -1.88f64, 26.0f64, 28.0f64, 36.0f64, ba)
  draw_tapered_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, cx, cy_h, cz, yaw, -1.12f64, 1.12f64, -1.14f64, 1.14f64, 1.16f64, 1.24f64, -2.20f64, -1.82f64, -2.26f64, -1.88f64, 30.0f64, 34.0f64, 44.0f64, ba)
  // Full-Width Crimson-Magenta OLED Tail-Light Bar
  let lr: f64 = if is_ghost {
    70.0f64
  } else {
    255.0f64
  }
  let lg: f64 = if is_ghost {
    255.0f64
  } else {
    32.0f64
  }
  let lb: f64 = if is_ghost {
    255.0f64
  } else {
    95.0f64
  }
  draw_tapered_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, cx, cy_h, cz, yaw, -0.94f64, 0.94f64, -0.92f64, 0.92f64, 0.52f64, 0.61f64, -2.20f64, -2.14f64, -2.18f64, -2.14f64, lr, lg, lb, 1.0f64)
  // Twin Translucent Blue-Orange Nitro Exhaust Cones
  if !is_ghost && frame_i % 4usize < 3usize {
    let fl: f64 = 0.35f64 + 0.22f64 * sin(frame_i as f64 * 0.85f64)
    draw_tapered_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, cx, cy_h, cz, yaw, -0.54f64, -0.38f64, -0.49f64, -0.43f64, 0.21f64, 0.31f64, -2.24f64 - fl, -2.18f64, -2.24f64 - fl, -2.18f64, 70.0f64, 215.0f64, 255.0f64, 0.78f64)
    draw_tapered_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, cx, cy_h, cz, yaw, 0.38f64, 0.54f64, 0.43f64, 0.49f64, 0.21f64, 0.31f64, -2.24f64 - fl, -2.18f64, -2.24f64 - fl, -2.18f64, 255.0f64, 155.0f64, 55.0f64, 0.78f64)
  }
}

fn track_center_x(z: f64) -> f64 {
  9.5f64 * sin(z * 0.045f64) + 3.2f64 * sin(z * 0.095f64)
}

fn track_elev_y(z: f64) -> f64 {
  1.8f64 * sin(z * 0.035f64)
}

fn render_act1_chat(rgb: &mut [u8], w: usize, h: usize, f: usize) {
  for py in 0usize..h {
    for px in 0usize..w {
      let i: usize = (py * w + px) * 3usize
      let grid: bool = px % 40usize == 0usize || py % 40usize == 0usize
      rgb[i] = if grid {
        16u8
      } else {
        9u8
      }
      rgb[i + 1usize] = if grid {
        22u8
      } else {
        12u8
      }
      rgb[i + 2usize] = if grid {
        36u8
      } else {
        22u8
      }
    }
  }
  blend_rect(rgb, w, h, 40usize, 30usize, 1200usize, 660usize, 14.0f64, 18.0f64, 32.0f64, 0.92f64)
  fill_rect(rgb, w, h, 40usize, 30usize, 1200usize, 56usize, 24u8, 34u8, 62u8)
  let hdr: [u8; 38] = [80u8, 72u8, 65u8, 83u8, 69u8, 70u8, 65u8, 66u8, 76u8, 69u8, 45u8, 53u8, 46u8, 50u8, 32u8, 86u8, 53u8, 32u8, 84u8, 82u8, 73u8, 45u8, 84u8, 69u8, 65u8, 67u8, 72u8, 69u8, 82u8, 32u8, 67u8, 79u8, 78u8, 83u8, 79u8, 76u8, 69u8, 32u8]
  draw_text(rgb, w, h, 64usize, 46usize, &hdr, 38usize, 3usize, 90u8, 245u8, 255u8)
  fill_rect(rgb, w, h, 64usize, 110usize, 1152usize, 96usize, 22u8, 28u8, 48u8)
  let p1: [u8; 34] = [85u8, 83u8, 69u8, 82u8, 62u8, 32u8, 66u8, 85u8, 73u8, 76u8, 68u8, 32u8, 51u8, 68u8, 32u8, 78u8, 69u8, 79u8, 45u8, 84u8, 79u8, 85u8, 71u8, 69u8, 32u8, 68u8, 82u8, 73u8, 70u8, 84u8, 32u8, 43u8, 32u8, 81u8]
  let p2: [u8; 31] = [81u8, 85u8, 65u8, 78u8, 84u8, 85u8, 77u8, 32u8, 71u8, 72u8, 79u8, 83u8, 84u8, 32u8, 84u8, 87u8, 73u8, 78u8, 32u8, 73u8, 78u8, 32u8, 80u8, 85u8, 82u8, 69u8, 32u8, 46u8, 80u8, 72u8, 32u8]
  draw_text(rgb, w, h, 84usize, 128usize, &p1, 34usize, 3usize, 255u8, 225u8, 95u8)
  draw_text(rgb, w, h, 84usize, 164usize, &p2, 31usize, 3usize, 255u8, 225u8, 95u8)
  let bar_n: usize = (220.0f64 + 180.0f64 * abs_f64(sin(f as f64 * 0.14f64))) as usize
  let bar_o: usize = (260.0f64 + 170.0f64 * abs_f64(cos(f as f64 * 0.11f64))) as usize
  let bar_h: usize = (240.0f64 + 190.0f64 * abs_f64(sin(f as f64 * 0.19f64 + 1.0f64))) as usize
  fill_rect(rgb, w, h, 64usize, 234usize, 560usize, 190usize, 18u8, 24u8, 40u8)
  let t_neon: [u8; 6] = [91u8, 78u8, 69u8, 79u8, 78u8, 93u8]
  let t_opus: [u8; 6] = [91u8, 79u8, 80u8, 85u8, 83u8, 93u8]
  let t_hyd: [u8; 10] = [91u8, 72u8, 89u8, 68u8, 82u8, 79u8, 71u8, 69u8, 78u8, 93u8]
  draw_text(rgb, w, h, 84usize, 252usize, &t_neon, 6usize, 3usize, 80u8, 230u8, 255u8)
  fill_rect(rgb, w, h, 84usize, 282usize, bar_n, 18usize, 60u8, 220u8, 255u8)
  draw_text(rgb, w, h, 84usize, 312usize, &t_opus, 6usize, 3usize, 210u8, 120u8, 255u8)
  fill_rect(rgb, w, h, 84usize, 342usize, bar_o, 18usize, 195u8, 95u8, 255u8)
  draw_text(rgb, w, h, 84usize, 372usize, &t_hyd, 10usize, 3usize, 70u8, 255u8, 165u8)
  fill_rect(rgb, w, h, 84usize, 400usize, bar_h, 18usize, 60u8, 255u8, 155u8)
  fill_rect(rgb, w, h, 656usize, 234usize, 560usize, 190usize, 18u8, 24u8, 40u8)
  let t_spd: [u8; 10] = [84u8, 79u8, 75u8, 47u8, 83u8, 32u8, 32u8, 32u8, 32u8, 58u8]
  draw_text(rgb, w, h, 680usize, 260usize, &t_spd, 10usize, 3usize, 160u8, 210u8, 255u8)
  draw_num(rgb, w, h, 880usize, 260usize, 3680usize, 4usize, 70u8, 255u8, 175u8)
  let t_ms: [u8; 10] = [76u8, 65u8, 84u8, 32u8, 77u8, 83u8, 32u8, 32u8, 32u8, 58u8]
  draw_text(rgb, w, h, 680usize, 320usize, &t_ms, 10usize, 3usize, 160u8, 210u8, 255u8)
  draw_num(rgb, w, h, 880usize, 320usize, 2usize, 4usize, 255u8, 220u8, 80u8)
  let t_kb: [u8; 10] = [80u8, 72u8, 66u8, 73u8, 78u8, 32u8, 75u8, 66u8, 32u8, 58u8]
  draw_text(rgb, w, h, 680usize, 380usize, &t_kb, 10usize, 3usize, 160u8, 210u8, 255u8)
  draw_num(rgb, w, h, 880usize, 380usize, 33usize, 4usize, 80u8, 240u8, 255u8)
  fill_rect(rgb, w, h, 64usize, 448usize, 1152usize, 216usize, 16u8, 28u8, 36u8)
  let r1: [u8; 37] = [65u8, 73u8, 62u8, 32u8, 80u8, 76u8, 65u8, 78u8, 58u8, 32u8, 51u8, 68u8, 32u8, 84u8, 79u8, 85u8, 71u8, 69u8, 32u8, 83u8, 80u8, 76u8, 73u8, 78u8, 69u8, 32u8, 43u8, 32u8, 80u8, 65u8, 67u8, 69u8, 74u8, 75u8, 65u8, 32u8, 32u8]
  let r2: [u8; 37] = [32u8, 32u8, 32u8, 32u8, 70u8, 65u8, 83u8, 84u8, 66u8, 65u8, 67u8, 75u8, 32u8, 87u8, 73u8, 68u8, 69u8, 66u8, 79u8, 68u8, 89u8, 32u8, 43u8, 32u8, 87u8, 69u8, 84u8, 32u8, 82u8, 69u8, 70u8, 76u8, 69u8, 67u8, 84u8, 32u8, 32u8]
  let r3: [u8; 30] = [32u8, 32u8, 32u8, 32u8, 69u8, 77u8, 73u8, 84u8, 84u8, 73u8, 78u8, 71u8, 32u8, 80u8, 85u8, 82u8, 69u8, 32u8, 46u8, 80u8, 72u8, 32u8, 65u8, 83u8, 84u8, 46u8, 46u8, 46u8, 32u8, 32u8]
  let vis1: usize = if f * 2usize / 3usize > 37usize {
    37usize
  } else {
    f * 2usize / 3usize
  }
  draw_text(rgb, w, h, 84usize, 470usize, &r1, vis1, 3usize, 95u8, 255u8, 195u8)
  if f > 55usize {
    let vis2: usize = if f - 55usize > 37usize {
      37usize
    } else {
      f - 55usize
    }
    draw_text(rgb, w, h, 84usize, 520usize, &r2, vis2, 3usize, 95u8, 255u8, 195u8)
  }
  if f > 105usize {
    let vis3: usize = if f - 105usize > 30usize {
      30usize
    } else {
      f - 105usize
    }
    draw_text(rgb, w, h, 84usize, 570usize, &r3, vis3, 3usize, 255u8, 190u8, 80u8)
  }
}

fn render_act2_dev(rgb: &mut [u8], w: usize, h: usize, f: usize) {
  let lf: usize = f - 180usize
  for py in 0usize..h {
    for px in 0usize..w {
      let i: usize = (py * w + px) * 3usize
      rgb[i] = 10u8
      rgb[i + 1usize] = 14u8
      rgb[i + 2usize] = 24u8
    }
  }
  fill_rect(rgb, w, h, 40usize, 30usize, 1200usize, 56usize, 26u8, 34u8, 58u8)
  let hdr: [u8; 34] = [65u8, 85u8, 84u8, 79u8, 78u8, 79u8, 77u8, 79u8, 85u8, 83u8, 32u8, 46u8, 80u8, 72u8, 32u8, 83u8, 89u8, 78u8, 84u8, 72u8, 69u8, 83u8, 73u8, 83u8, 32u8, 43u8, 32u8, 66u8, 85u8, 73u8, 76u8, 68u8, 32u8, 32u8]
  draw_text(rgb, w, h, 64usize, 46usize, &hdr, 34usize, 3usize, 90u8, 255u8, 200u8)
  fill_rect(rgb, w, h, 40usize, 100usize, 700usize, 590usize, 14u8, 18u8, 30u8)
  let c1: [u8; 28] = [70u8, 78u8, 32u8, 80u8, 65u8, 67u8, 69u8, 74u8, 75u8, 65u8, 95u8, 76u8, 65u8, 84u8, 40u8, 83u8, 76u8, 73u8, 80u8, 44u8, 32u8, 70u8, 90u8, 44u8, 32u8, 77u8, 85u8, 41u8]
  let c2: [u8; 28] = [70u8, 78u8, 32u8, 82u8, 65u8, 83u8, 84u8, 69u8, 82u8, 95u8, 84u8, 82u8, 73u8, 95u8, 90u8, 40u8, 82u8, 71u8, 66u8, 44u8, 32u8, 90u8, 66u8, 85u8, 70u8, 41u8, 32u8, 32u8]
  let c3: [u8; 28] = [70u8, 78u8, 32u8, 68u8, 82u8, 65u8, 87u8, 95u8, 70u8, 65u8, 83u8, 84u8, 66u8, 65u8, 67u8, 75u8, 95u8, 67u8, 65u8, 82u8, 95u8, 51u8, 68u8, 40u8, 41u8, 32u8, 32u8, 32u8]
  let c4: [u8; 28] = [70u8, 78u8, 32u8, 81u8, 85u8, 65u8, 78u8, 84u8, 85u8, 77u8, 95u8, 87u8, 65u8, 86u8, 69u8, 95u8, 82u8, 73u8, 78u8, 71u8, 40u8, 41u8, 32u8, 32u8, 32u8, 32u8, 32u8, 32u8]
  draw_text(rgb, w, h, 64usize, 130usize, &c1, 28usize, 3usize, 130u8, 220u8, 255u8)
  draw_text(rgb, w, h, 64usize, 190usize, &c2, 28usize, 3usize, 130u8, 220u8, 255u8)
  draw_text(rgb, w, h, 64usize, 250usize, &c3, 28usize, 3usize, 210u8, 165u8, 255u8)
  draw_text(rgb, w, h, 64usize, 310usize, &c4, 28usize, 3usize, 80u8, 255u8, 240u8)
  let prog_w: usize = lf * 640usize / 150usize
  fill_rect(rgb, w, h, 64usize, 590usize, 640usize, 36usize, 28u8, 36u8, 56u8)
  fill_rect(rgb, w, h, 64usize, 590usize, prog_w, 36usize, 70u8, 255u8, 170u8)
  fill_rect(rgb, w, h, 764usize, 100usize, 476usize, 590usize, 14u8, 18u8, 30u8)
  let b1: [u8; 22] = [65u8, 83u8, 84u8, 32u8, 83u8, 89u8, 78u8, 84u8, 72u8, 58u8, 32u8, 50u8, 46u8, 55u8, 50u8, 32u8, 77u8, 83u8, 32u8, 79u8, 75u8, 32u8]
  let b2: [u8; 22] = [80u8, 72u8, 65u8, 83u8, 69u8, 67u8, 32u8, 67u8, 72u8, 69u8, 67u8, 75u8, 58u8, 32u8, 48u8, 32u8, 69u8, 82u8, 82u8, 32u8, 79u8, 75u8]
  let b3: [u8; 22] = [65u8, 82u8, 77u8, 54u8, 52u8, 32u8, 79u8, 51u8, 32u8, 66u8, 85u8, 73u8, 76u8, 68u8, 58u8, 32u8, 80u8, 65u8, 83u8, 83u8, 32u8, 32u8]
  let b4: [u8; 22] = [49u8, 48u8, 75u8, 32u8, 80u8, 65u8, 67u8, 69u8, 74u8, 75u8, 65u8, 58u8, 32u8, 48u8, 46u8, 49u8, 54u8, 53u8, 32u8, 77u8, 83u8, 32u8]
  let b5: [u8; 22] = [57u8, 55u8, 49u8, 32u8, 70u8, 80u8, 83u8, 32u8, 51u8, 68u8, 32u8, 82u8, 69u8, 78u8, 68u8, 69u8, 82u8, 58u8, 32u8, 79u8, 75u8, 32u8]
  if lf >= 10usize {
    fill_rect(rgb, w, h, 784usize, 130usize, 436usize, 64usize, 20u8, 68u8, 52u8)
    draw_text(rgb, w, h, 800usize, 150usize, &b1, 22usize, 3usize, 110u8, 255u8, 175u8)
  }
  if lf >= 35usize {
    fill_rect(rgb, w, h, 784usize, 214usize, 436usize, 64usize, 20u8, 68u8, 52u8)
    draw_text(rgb, w, h, 800usize, 234usize, &b2, 22usize, 3usize, 110u8, 255u8, 175u8)
  }
  if lf >= 60usize {
    fill_rect(rgb, w, h, 784usize, 298usize, 436usize, 64usize, 20u8, 68u8, 52u8)
    draw_text(rgb, w, h, 800usize, 318usize, &b3, 22usize, 3usize, 110u8, 255u8, 175u8)
  }
  if lf >= 85usize {
    fill_rect(rgb, w, h, 784usize, 382usize, 436usize, 64usize, 20u8, 68u8, 52u8)
    draw_text(rgb, w, h, 800usize, 402usize, &b4, 22usize, 3usize, 110u8, 255u8, 175u8)
  }
  if lf >= 110usize {
    fill_rect(rgb, w, h, 784usize, 466usize, 436usize, 64usize, 24u8, 88u8, 96u8)
    draw_text(rgb, w, h, 800usize, 486usize, &b5, 22usize, 3usize, 90u8, 255u8, 255u8)
  }
}

// Full Masterpiece 3D World Renderer (palette_id: 0=Neo-Touge Twilight, 1=Alpine Aurora Ice, 2=Orbital Glass Skyway)
fn render_3d_world(rgb: &mut [u8], zbuf: &mut [f32], w: usize, h: usize, lf: usize, palette_id: usize) {
  let t_sec: f64 = lf as f64 / 60.0f64
  for i in 0usize..w * h {
    zbuf[i] = 1e6f32
  }
  // 1. Atmospheric Gradient Sky + Layered Mountain Ridges + Distant Skyline
  for py in 0usize..340usize {
    let t: f64 = py as f64 / 340.0f64
    let sr: u8 = if palette_id == 0usize {
      clamp_u8(16.0f64 + 195.0f64 * t * t)
    } else if palette_id == 1usize {
      clamp_u8(10.0f64 + 45.0f64 * t)
    } else {
      clamp_u8(20.0f64 + 105.0f64 * t)
    }
    let sg: u8 = if palette_id == 0usize {
      clamp_u8(12.0f64 + 78.0f64 * t)
    } else if palette_id == 1usize {
      clamp_u8(36.0f64 + 150.0f64 * t)
    } else {
      clamp_u8(12.0f64 + 45.0f64 * t)
    }
    let sb: u8 = if palette_id == 0usize {
      clamp_u8(54.0f64 + 85.0f64 * (1.0f64 - t))
    } else if palette_id == 1usize {
      clamp_u8(88.0f64 + 140.0f64 * (1.0f64 - t))
    } else {
      clamp_u8(68.0f64 + 168.0f64 * t)
    }
    for px in 0usize..w {
      let i: usize = (py * w + px) * 3usize
      let m_far: usize = 225usize + (34.0f64 * sin(px as f64 * 0.005f64 + 0.8f64) + 18.0f64 * cos(px as f64 * 0.015f64)) as usize
      let m_near: usize = 262usize + (26.0f64 * sin(px as f64 * 0.011f64 + 2.1f64) + 14.0f64 * cos(px as f64 * 0.024f64)) as usize
      if py > m_near {
        rgb[i] = 14u8
        rgb[i + 1usize] = 16u8
        rgb[i + 2usize] = 28u8
      } else if py > m_far {
        rgb[i] = if palette_id == 1usize {
          24u8
        } else {
          26u8
        }
        rgb[i + 1usize] = if palette_id == 1usize {
          42u8
        } else {
          24u8
        }
        rgb[i + 2usize] = if palette_id == 1usize {
          68u8
        } else {
          46u8
        }
      } else {
        rgb[i] = sr
        rgb[i + 1usize] = sg
        rgb[i + 2usize] = sb
      }
    }
  }
  // Twilight Sun / Aurora Disc
  if palette_id == 0usize {
    draw_disc(rgb, w, h, 880i64, 165i64, 74i64, 255.0f64, 115.0f64, 65.0f64, 0.85f64)
  } else if palette_id == 1usize {
    draw_disc(rgb, w, h, 420i64, 150i64, 90i64, 80.0f64, 255.0f64, 195.0f64, 0.42f64)
  } else {
    draw_disc(rgb, w, h, 640i64, 155i64, 82i64, 175.0f64, 95.0f64, 255.0f64, 0.65f64)
  }
  // Glowing Distant Bay Skyline Silhouettes + Twinkling Windows
  for b_i in 0usize..22usize {
    let bx: usize = b_i * 58usize + 8usize
    let bh: usize = 36usize + (b_i * 37usize + 19usize) % 68usize
    let by: usize = 335usize - bh
    fill_rect(rgb, w, h, bx, by, 42usize, bh, 16u8, 20u8, 36u8)
    for wy in 0usize..bh / 10usize {
      for wx in 0usize..4usize {
        if (b_i + wy + wx) % 3usize == 0usize {
          let wr: u8 = if palette_id == 1usize {
            110u8
          } else if (b_i + wx) % 2usize == 0usize {
            255u8
          } else {
            80u8
          }
          let wg: u8 = if palette_id == 1usize {
            245u8
          } else if (b_i + wx) % 2usize == 0usize {
            205u8
          } else {
            225u8
          }
          let wb: u8 = if palette_id == 1usize {
            235u8
          } else if (b_i + wx) % 2usize == 0usize {
            110u8
          } else {
            255u8
          }
          fill_rect(rgb, w, h, bx + 6usize + wx * 9usize, by + 6usize + wy * 9usize, 4usize, 4usize, wr, wg, wb)
        }
      }
    }
  }
  // Rain-slick lower ground
  for py in 340usize..h {
    let gt: f64 = (py - 340usize) as f64 / 380.0f64
    for px in 0usize..w {
      let i: usize = (py * w + px) * 3usize
      rgb[i] = clamp_u8(14.0f64 + 8.0f64 * gt)
      rgb[i + 1usize] = clamp_u8(16.0f64 + 10.0f64 * gt)
      rgb[i + 2usize] = clamp_u8(28.0f64 + 12.0f64 * gt)
    }
  }
  // Hero Car & Cinematic 3/4 Drift Camera
  let car_z: f64 = t_sec * 34.0f64
  let car_x: f64 = track_center_x(car_z) + 1.8f64 * sin(t_sec * 1.4f64)
  let car_y: f64 = track_elev_y(car_z)
  let dz_ahead: f64 = 1.5f64
  let road_dx: f64 = track_center_x(car_z + dz_ahead) - track_center_x(car_z)
  let road_yaw: f64 = road_dx / dz_ahead
  let slip_ang: f64 = 0.48f64 * sin(t_sec * 1.45f64 + 0.6f64)
  let car_yaw: f64 = road_yaw + slip_ang
  let steer_ang: f64 = -slip_ang * 0.90f64
  let cam_yaw: f64 = road_yaw * 0.60f64 + 0.14f64 * sin(t_sec * 1.2f64)
  let cam_roll: f64 = -0.055f64 * sin(t_sec * 1.45f64 + 0.6f64)
  let cam_cy: f64 = cos(cam_yaw)
  let cam_sy: f64 = sin(cam_yaw)
  let cam_x: f64 = car_x - 6.9f64 * cam_sy
  let cam_y: f64 = car_y + 2.55f64
  let cam_z: f64 = car_z - 6.9f64 * cam_cy
  // 2. 3D Z-Buffered Banked Road + Wet-Asphalt Specular Reflections + Viaducts + Gantries
  let seg_len: f64 = 3.2f64
  let z_start: f64 = car_z - 4.0f64
  for s in 0usize..42usize {
    let za: f64 = z_start + s as f64 * seg_len
    let zb: f64 = za + seg_len
    let xa: f64 = track_center_x(za)
    let xb: f64 = track_center_x(zb)
    let ya: f64 = track_elev_y(za)
    let yb: f64 = track_elev_y(zb)
    let hw: f64 = 6.2f64
    let stripe: bool = (za / seg_len) as usize % 2usize == 0usize
    let r_c: u8 = if palette_id == 1usize {
      if stripe {
        48u8
      } else {
        40u8
      }
    } else {
      if stripe {
        34u8
      } else {
        28u8
      }
    }
    let g_c: u8 = if palette_id == 1usize {
      if stripe {
        58u8
      } else {
        50u8
      }
    } else {
      if stripe {
        36u8
      } else {
        30u8
      }
    }
    let b_c: u8 = if palette_id == 1usize {
      if stripe {
        78u8
      } else {
        68u8
      }
    } else {
      if stripe {
        48u8
      } else {
        42u8
      }
    }
    draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, xa - hw, ya, za, xa + hw, ya, za, xb + hw, yb, zb, xb - hw, yb, zb, r_c, g_c, b_c, 1.0f64)
    // Wet-Asphalt Specular Reflection Streaks (shimmering cyan & magenta edge reflections)
    draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, xa - hw + 0.25f64, ya + 0.01f64, za, xa - hw + 0.85f64, ya + 0.01f64, za, xb - hw + 0.85f64, yb + 0.01f64, zb, xb - hw + 0.25f64, yb + 0.01f64, zb, 40u8, 195u8, 255u8, 0.28f64)
    draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, xa + hw - 0.85f64, ya + 0.01f64, za, xa + hw - 0.25f64, ya + 0.01f64, za, xb + hw - 0.25f64, yb + 0.01f64, zb, xb + hw - 0.85f64, yb + 0.01f64, zb, 255u8, 60u8, 155u8, 0.28f64)
    // Dual Drift Skidmarks
    draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, xa - 1.4f64, ya + 0.02f64, za, xa - 1.0f64, ya + 0.02f64, za, xb - 1.0f64, yb + 0.02f64, zb, xb - 1.4f64, yb + 0.02f64, zb, 16u8, 16u8, 22u8, 1.0f64)
    draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, xa + 0.6f64, ya + 0.02f64, za, xa + 1.0f64, ya + 0.02f64, za, xb + 1.0f64, yb + 0.02f64, zb, xb + 0.6f64, yb + 0.02f64, zb, 16u8, 16u8, 22u8, 1.0f64)
    // Sleek Guardrails
    draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, xa - hw, ya, za, xa - hw, ya + 0.82f64, za, xb - hw, yb + 0.82f64, zb, xb - hw, yb, zb, if stripe {
      45u8
    } else {
      28u8
    }, if stripe {
      225u8
    } else {
      155u8
    }, 255u8, 1.0f64)
    draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, xa + hw, ya, za, xa + hw, ya + 0.82f64, za, xb + hw, yb + 0.82f64, zb, xb + hw, yb, zb, 255u8, if stripe {
      55u8
    } else {
      32u8
    }, if stripe {
      145u8
    } else {
      98u8
    }, 1.0f64)
    // Highway Gantries & Roadside Lanterns every 8 segments
    if s % 8usize == 4usize {
      draw_tapered_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, xa - hw, ya, za, 0.0f64, -0.22f64, 0.22f64, -0.18f64, 0.18f64, 0.0f64, 5.2f64, -0.22f64, 0.22f64, -0.18f64, 0.18f64, 48.0f64, 225.0f64, 255.0f64, 0.90f64)
      draw_tapered_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, xa + hw, ya, za, 0.0f64, -0.22f64, 0.22f64, -0.18f64, 0.18f64, 0.0f64, 5.2f64, -0.22f64, 0.22f64, -0.18f64, 0.18f64, 255.0f64, 65.0f64, 175.0f64, 0.90f64)
      draw_tapered_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, xa, ya, za, 0.0f64, -hw, hw, -hw, hw, 4.95f64, 5.30f64, -0.22f64, 0.22f64, -0.18f64, 0.18f64, 120.0f64, 255.0f64, 215.0f64, 0.85f64)
    }
  }
  // 3. Rival Sculpted Fastbacks
  let r1_z: f64 = car_z + 18.0f64 + 3.0f64 * cos(t_sec)
  let r1_x: f64 = track_center_x(r1_z) - 2.1f64
  draw_fastback_car_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, r1_x, track_elev_y(r1_z), r1_z, 0.26f64, -0.22f64, 245.0f64, 175.0f64, 38.0f64, false, lf)
  let r2_z: f64 = car_z + 32.0f64 - 2.0f64 * sin(t_sec * 0.8f64)
  let r2_x: f64 = track_center_x(r2_z) + 2.2f64
  draw_fastback_car_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, r2_x, track_elev_y(r2_z), r2_z, -0.22f64, 0.18f64, 155.0f64, 75.0f64, 255.0f64, false, lf)
  // 4. Quantum Superposition Ghost Twin + Crystalline Wave-Interference Ring
  let q_z: f64 = car_z + 4.8f64 + 6.5f64 * sin(t_sec * 0.9f64)
  let q_x: f64 = track_center_x(q_z) - 2.4f64 * cos(t_sec * 1.1f64)
  draw_fastback_car_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, q_x, track_elev_y(q_z), q_z, car_yaw * 0.9f64, steer_ang, 45.0f64, 235.0f64, 255.0f64, true, lf)
  let ring_r: i64 = (45usize + lf * 3usize % 95usize) as i64
  draw_ring_add(rgb, w, h, 495i64, 430i64, ring_r, ring_r + 5i64, 65.0f64, 240.0f64, 255.0f64, 0.45f64)
  // 5. Hero Sculpted Fastback Widebody Drift Car
  let hero_r: f64 = if palette_id == 1usize {
    65.0f64
  } else if palette_id == 2usize {
    185.0f64
  } else {
    225.0f64
  }
  let hero_g: f64 = if palette_id == 1usize {
    185.0f64
  } else if palette_id == 2usize {
    75.0f64
  } else {
    32.0f64
  }
  let hero_b: f64 = if palette_id == 1usize {
    255.0f64
  } else if palette_id == 2usize {
    255.0f64
  } else {
    78.0f64
  }
  draw_fastback_car_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cam_roll, car_x, car_y, car_z, car_yaw, steer_ang, hero_r, hero_g, hero_b, false, lf)
  // Soft OLED Tail-Light Bloom + Volumetric Smoke Ribbons + Molten Guardrail Sparks
  draw_disc(rgb, w, h, 640i64, 545i64, 34i64, 255.0f64, 45.0f64, 110.0f64, 0.24f64)
  for sm in 0usize..7usize {
    let sx: i64 = (525.0f64 + 190.0f64 * sin((lf + sm * 7usize) as f64 * 0.17f64)) as i64
    let sy_p: i64 = (525.0f64 + 18.0f64 * cos((lf + sm * 5usize) as f64 * 0.23f64)) as i64
    draw_disc(rgb, w, h, sx, sy_p, 22i64 + sm as i64 * 4i64, 220.0f64, 230.0f64, 245.0f64, 0.26f64)
  }
  if lf % 8usize < 4usize {
    for sp in 0usize..6usize {
      let spx: i64 = 720i64 + sp as i64 * 16i64
      let spy: i64 = 490i64 - ((lf * 13usize + sp * 29usize) % 42usize) as i64
      draw_disc(rgb, w, h, spx, spy, 4i64, 255.0f64, 215.0f64, 70.0f64, 0.9f64)
    }
  }
  // 6. Tasteful Translucent Editorial Glass HUD
  blend_rect(rgb, w, h, 28usize, 22usize, 520usize, 82usize, 10.0f64, 14.0f64, 26.0f64, 0.72f64)
  let h_kmh: [u8; 4] = [75u8, 77u8, 72u8, 58u8]
  draw_text(rgb, w, h, 46usize, 36usize, &h_kmh, 4usize, 3usize, 145u8, 205u8, 255u8)
  let kmh_v: usize = (152.0f64 + 28.0f64 * sin(t_sec * 1.2f64)) as usize
  draw_num(rgb, w, h, 126usize, 32usize, kmh_v, 4usize, 75u8, 255u8, 190u8)
  let h_dr: [u8; 6] = [68u8, 82u8, 73u8, 70u8, 84u8, 58u8]
  draw_text(rgb, w, h, 252usize, 36usize, &h_dr, 6usize, 3usize, 255u8, 195u8, 65u8)
  draw_num(rgb, w, h, 370usize, 32usize, 14800usize + lf * 41usize, 4usize, 255u8, 225u8, 85u8)
  // Segmented RPM Tach Bar
  for seg in 0usize..18usize {
    let lit: bool = seg < 12usize + lf / 3usize % 6usize
    let sr_b: u8 = if !lit {
      28u8
    } else if seg > 14usize {
      255u8
    } else {
      75u8
    }
    let sg_b: u8 = if !lit {
      34u8
    } else if seg > 14usize {
      65u8
    } else {
      245u8
    }
    let sb_b: u8 = if !lit {
      48u8
    } else if seg > 14usize {
      95u8
    } else {
      205u8
    }
    fill_rect(rgb, w, h, 46usize + seg * 26usize, 74usize, 20usize, 14usize, sr_b, sg_b, sb_b)
  }
  blend_rect(rgb, w, h, 830usize, 22usize, 422usize, 82usize, 10.0f64, 14.0f64, 26.0f64, 0.72f64)
  let h_fps: [u8; 4] = [70u8, 80u8, 83u8, 58u8]
  draw_text(rgb, w, h, 848usize, 36usize, &h_fps, 4usize, 3usize, 80u8, 245u8, 255u8)
  draw_num(rgb, w, h, 930usize, 32usize, 971usize, 4usize, 80u8, 255u8, 220u8)
  let h_x: [u8; 7] = [55u8, 56u8, 88u8, 32u8, 80u8, 89u8, 32u8]
  draw_text(rgb, w, h, 1055usize, 36usize, &h_x, 7usize, 3usize, 255u8, 120u8, 210u8)
  // Live 3D Track Minimap
  for ms in 0usize..24usize {
    let mz: f64 = car_z + ms as f64 * 5.0f64
    let mx: usize = (1180.0f64 + track_center_x(mz) * 1.4f64) as usize
    let my: usize = 94usize - ms * 2usize
    fill_rect(rgb, w, h, mx, my, 4usize, 4usize, if ms == 0usize {
      255u8
    } else {
      90u8
    }, if ms == 0usize {
      90u8
    } else {
      225u8
    }, 255u8)
  }
}

fn render_frame(rgb: &mut [u8], zbuf: &mut [f32], w: usize, h: usize, f: usize) {
  if f < 180usize {
    render_act1_chat(rgb, w, h, f)
  } else if f < 330usize {
    render_act2_dev(rgb, w, h, f)
  } else {
    render_3d_world(rgb, zbuf, w, h, f - 330usize, 0usize)
  }
}

fn save_frame_ppm(f: usize, w: usize, h: usize, rgb: &[u8]) -> i32 {
  if f == 0usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_000.ppm", w, h, rgb)
  } else if f == 1usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_001.ppm", w, h, rgb)
  } else if f == 2usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_002.ppm", w, h, rgb)
  } else if f == 3usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_003.ppm", w, h, rgb)
  } else if f == 4usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_004.ppm", w, h, rgb)
  } else if f == 5usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_005.ppm", w, h, rgb)
  } else if f == 6usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_006.ppm", w, h, rgb)
  } else if f == 7usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_007.ppm", w, h, rgb)
  } else if f == 8usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_008.ppm", w, h, rgb)
  } else if f == 9usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_009.ppm", w, h, rgb)
  } else if f == 10usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_010.ppm", w, h, rgb)
  } else if f == 11usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_011.ppm", w, h, rgb)
  } else if f == 12usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_012.ppm", w, h, rgb)
  } else if f == 13usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_013.ppm", w, h, rgb)
  } else if f == 14usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_014.ppm", w, h, rgb)
  } else if f == 15usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_015.ppm", w, h, rgb)
  } else if f == 16usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_016.ppm", w, h, rgb)
  } else if f == 17usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_017.ppm", w, h, rgb)
  } else if f == 18usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_018.ppm", w, h, rgb)
  } else if f == 19usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_019.ppm", w, h, rgb)
  } else if f == 20usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_020.ppm", w, h, rgb)
  } else if f == 21usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_021.ppm", w, h, rgb)
  } else if f == 22usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_022.ppm", w, h, rgb)
  } else if f == 23usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_023.ppm", w, h, rgb)
  } else if f == 24usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_024.ppm", w, h, rgb)
  } else if f == 25usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_025.ppm", w, h, rgb)
  } else if f == 26usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_026.ppm", w, h, rgb)
  } else if f == 27usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_027.ppm", w, h, rgb)
  } else if f == 28usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_028.ppm", w, h, rgb)
  } else if f == 29usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_029.ppm", w, h, rgb)
  } else if f == 30usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_030.ppm", w, h, rgb)
  } else if f == 31usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_031.ppm", w, h, rgb)
  } else if f == 32usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_032.ppm", w, h, rgb)
  } else if f == 33usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_033.ppm", w, h, rgb)
  } else if f == 34usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_034.ppm", w, h, rgb)
  } else if f == 35usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_035.ppm", w, h, rgb)
  } else if f == 36usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_036.ppm", w, h, rgb)
  } else if f == 37usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_037.ppm", w, h, rgb)
  } else if f == 38usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_038.ppm", w, h, rgb)
  } else if f == 39usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_039.ppm", w, h, rgb)
  } else if f == 40usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_040.ppm", w, h, rgb)
  } else if f == 41usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_041.ppm", w, h, rgb)
  } else if f == 42usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_042.ppm", w, h, rgb)
  } else if f == 43usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_043.ppm", w, h, rgb)
  } else if f == 44usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_044.ppm", w, h, rgb)
  } else if f == 45usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_045.ppm", w, h, rgb)
  } else if f == 46usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_046.ppm", w, h, rgb)
  } else if f == 47usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_047.ppm", w, h, rgb)
  } else if f == 48usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_048.ppm", w, h, rgb)
  } else if f == 49usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_049.ppm", w, h, rgb)
  } else if f == 50usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_050.ppm", w, h, rgb)
  } else if f == 51usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_051.ppm", w, h, rgb)
  } else if f == 52usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_052.ppm", w, h, rgb)
  } else if f == 53usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_053.ppm", w, h, rgb)
  } else if f == 54usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_054.ppm", w, h, rgb)
  } else if f == 55usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_055.ppm", w, h, rgb)
  } else if f == 56usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_056.ppm", w, h, rgb)
  } else if f == 57usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_057.ppm", w, h, rgb)
  } else if f == 58usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_058.ppm", w, h, rgb)
  } else if f == 59usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_059.ppm", w, h, rgb)
  } else if f == 60usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_060.ppm", w, h, rgb)
  } else if f == 61usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_061.ppm", w, h, rgb)
  } else if f == 62usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_062.ppm", w, h, rgb)
  } else if f == 63usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_063.ppm", w, h, rgb)
  } else if f == 64usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_064.ppm", w, h, rgb)
  } else if f == 65usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_065.ppm", w, h, rgb)
  } else if f == 66usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_066.ppm", w, h, rgb)
  } else if f == 67usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_067.ppm", w, h, rgb)
  } else if f == 68usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_068.ppm", w, h, rgb)
  } else if f == 69usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_069.ppm", w, h, rgb)
  } else if f == 70usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_070.ppm", w, h, rgb)
  } else if f == 71usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_071.ppm", w, h, rgb)
  } else if f == 72usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_072.ppm", w, h, rgb)
  } else if f == 73usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_073.ppm", w, h, rgb)
  } else if f == 74usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_074.ppm", w, h, rgb)
  } else if f == 75usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_075.ppm", w, h, rgb)
  } else if f == 76usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_076.ppm", w, h, rgb)
  } else if f == 77usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_077.ppm", w, h, rgb)
  } else if f == 78usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_078.ppm", w, h, rgb)
  } else if f == 79usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_079.ppm", w, h, rgb)
  } else if f == 80usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_080.ppm", w, h, rgb)
  } else if f == 81usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_081.ppm", w, h, rgb)
  } else if f == 82usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_082.ppm", w, h, rgb)
  } else if f == 83usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_083.ppm", w, h, rgb)
  } else if f == 84usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_084.ppm", w, h, rgb)
  } else if f == 85usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_085.ppm", w, h, rgb)
  } else if f == 86usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_086.ppm", w, h, rgb)
  } else if f == 87usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_087.ppm", w, h, rgb)
  } else if f == 88usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_088.ppm", w, h, rgb)
  } else if f == 89usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_089.ppm", w, h, rgb)
  } else if f == 90usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_090.ppm", w, h, rgb)
  } else if f == 91usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_091.ppm", w, h, rgb)
  } else if f == 92usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_092.ppm", w, h, rgb)
  } else if f == 93usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_093.ppm", w, h, rgb)
  } else if f == 94usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_094.ppm", w, h, rgb)
  } else if f == 95usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_095.ppm", w, h, rgb)
  } else if f == 96usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_096.ppm", w, h, rgb)
  } else if f == 97usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_097.ppm", w, h, rgb)
  } else if f == 98usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_098.ppm", w, h, rgb)
  } else if f == 99usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_099.ppm", w, h, rgb)
  } else if f == 100usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_100.ppm", w, h, rgb)
  } else if f == 101usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_101.ppm", w, h, rgb)
  } else if f == 102usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_102.ppm", w, h, rgb)
  } else if f == 103usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_103.ppm", w, h, rgb)
  } else if f == 104usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_104.ppm", w, h, rgb)
  } else if f == 105usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_105.ppm", w, h, rgb)
  } else if f == 106usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_106.ppm", w, h, rgb)
  } else if f == 107usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_107.ppm", w, h, rgb)
  } else if f == 108usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_108.ppm", w, h, rgb)
  } else if f == 109usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_109.ppm", w, h, rgb)
  } else if f == 110usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_110.ppm", w, h, rgb)
  } else if f == 111usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_111.ppm", w, h, rgb)
  } else if f == 112usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_112.ppm", w, h, rgb)
  } else if f == 113usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_113.ppm", w, h, rgb)
  } else if f == 114usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_114.ppm", w, h, rgb)
  } else if f == 115usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_115.ppm", w, h, rgb)
  } else if f == 116usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_116.ppm", w, h, rgb)
  } else if f == 117usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_117.ppm", w, h, rgb)
  } else if f == 118usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_118.ppm", w, h, rgb)
  } else if f == 119usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_119.ppm", w, h, rgb)
  } else if f == 120usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_120.ppm", w, h, rgb)
  } else if f == 121usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_121.ppm", w, h, rgb)
  } else if f == 122usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_122.ppm", w, h, rgb)
  } else if f == 123usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_123.ppm", w, h, rgb)
  } else if f == 124usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_124.ppm", w, h, rgb)
  } else if f == 125usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_125.ppm", w, h, rgb)
  } else if f == 126usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_126.ppm", w, h, rgb)
  } else if f == 127usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_127.ppm", w, h, rgb)
  } else if f == 128usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_128.ppm", w, h, rgb)
  } else if f == 129usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_129.ppm", w, h, rgb)
  } else if f == 130usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_130.ppm", w, h, rgb)
  } else if f == 131usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_131.ppm", w, h, rgb)
  } else if f == 132usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_132.ppm", w, h, rgb)
  } else if f == 133usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_133.ppm", w, h, rgb)
  } else if f == 134usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_134.ppm", w, h, rgb)
  } else if f == 135usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_135.ppm", w, h, rgb)
  } else if f == 136usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_136.ppm", w, h, rgb)
  } else if f == 137usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_137.ppm", w, h, rgb)
  } else if f == 138usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_138.ppm", w, h, rgb)
  } else if f == 139usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_139.ppm", w, h, rgb)
  } else if f == 140usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_140.ppm", w, h, rgb)
  } else if f == 141usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_141.ppm", w, h, rgb)
  } else if f == 142usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_142.ppm", w, h, rgb)
  } else if f == 143usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_143.ppm", w, h, rgb)
  } else if f == 144usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_144.ppm", w, h, rgb)
  } else if f == 145usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_145.ppm", w, h, rgb)
  } else if f == 146usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_146.ppm", w, h, rgb)
  } else if f == 147usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_147.ppm", w, h, rgb)
  } else if f == 148usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_148.ppm", w, h, rgb)
  } else if f == 149usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_149.ppm", w, h, rgb)
  } else if f == 150usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_150.ppm", w, h, rgb)
  } else if f == 151usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_151.ppm", w, h, rgb)
  } else if f == 152usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_152.ppm", w, h, rgb)
  } else if f == 153usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_153.ppm", w, h, rgb)
  } else if f == 154usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_154.ppm", w, h, rgb)
  } else if f == 155usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_155.ppm", w, h, rgb)
  } else if f == 156usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_156.ppm", w, h, rgb)
  } else if f == 157usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_157.ppm", w, h, rgb)
  } else if f == 158usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_158.ppm", w, h, rgb)
  } else if f == 159usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_159.ppm", w, h, rgb)
  } else if f == 160usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_160.ppm", w, h, rgb)
  } else if f == 161usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_161.ppm", w, h, rgb)
  } else if f == 162usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_162.ppm", w, h, rgb)
  } else if f == 163usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_163.ppm", w, h, rgb)
  } else if f == 164usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_164.ppm", w, h, rgb)
  } else if f == 165usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_165.ppm", w, h, rgb)
  } else if f == 166usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_166.ppm", w, h, rgb)
  } else if f == 167usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_167.ppm", w, h, rgb)
  } else if f == 168usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_168.ppm", w, h, rgb)
  } else if f == 169usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_169.ppm", w, h, rgb)
  } else if f == 170usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_170.ppm", w, h, rgb)
  } else if f == 171usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_171.ppm", w, h, rgb)
  } else if f == 172usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_172.ppm", w, h, rgb)
  } else if f == 173usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_173.ppm", w, h, rgb)
  } else if f == 174usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_174.ppm", w, h, rgb)
  } else if f == 175usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_175.ppm", w, h, rgb)
  } else if f == 176usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_176.ppm", w, h, rgb)
  } else if f == 177usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_177.ppm", w, h, rgb)
  } else if f == 178usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_178.ppm", w, h, rgb)
  } else if f == 179usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_179.ppm", w, h, rgb)
  } else if f == 180usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_180.ppm", w, h, rgb)
  } else if f == 181usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_181.ppm", w, h, rgb)
  } else if f == 182usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_182.ppm", w, h, rgb)
  } else if f == 183usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_183.ppm", w, h, rgb)
  } else if f == 184usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_184.ppm", w, h, rgb)
  } else if f == 185usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_185.ppm", w, h, rgb)
  } else if f == 186usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_186.ppm", w, h, rgb)
  } else if f == 187usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_187.ppm", w, h, rgb)
  } else if f == 188usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_188.ppm", w, h, rgb)
  } else if f == 189usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_189.ppm", w, h, rgb)
  } else if f == 190usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_190.ppm", w, h, rgb)
  } else if f == 191usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_191.ppm", w, h, rgb)
  } else if f == 192usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_192.ppm", w, h, rgb)
  } else if f == 193usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_193.ppm", w, h, rgb)
  } else if f == 194usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_194.ppm", w, h, rgb)
  } else if f == 195usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_195.ppm", w, h, rgb)
  } else if f == 196usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_196.ppm", w, h, rgb)
  } else if f == 197usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_197.ppm", w, h, rgb)
  } else if f == 198usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_198.ppm", w, h, rgb)
  } else if f == 199usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_199.ppm", w, h, rgb)
  } else if f == 200usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_200.ppm", w, h, rgb)
  } else if f == 201usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_201.ppm", w, h, rgb)
  } else if f == 202usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_202.ppm", w, h, rgb)
  } else if f == 203usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_203.ppm", w, h, rgb)
  } else if f == 204usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_204.ppm", w, h, rgb)
  } else if f == 205usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_205.ppm", w, h, rgb)
  } else if f == 206usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_206.ppm", w, h, rgb)
  } else if f == 207usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_207.ppm", w, h, rgb)
  } else if f == 208usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_208.ppm", w, h, rgb)
  } else if f == 209usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_209.ppm", w, h, rgb)
  } else if f == 210usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_210.ppm", w, h, rgb)
  } else if f == 211usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_211.ppm", w, h, rgb)
  } else if f == 212usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_212.ppm", w, h, rgb)
  } else if f == 213usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_213.ppm", w, h, rgb)
  } else if f == 214usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_214.ppm", w, h, rgb)
  } else if f == 215usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_215.ppm", w, h, rgb)
  } else if f == 216usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_216.ppm", w, h, rgb)
  } else if f == 217usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_217.ppm", w, h, rgb)
  } else if f == 218usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_218.ppm", w, h, rgb)
  } else if f == 219usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_219.ppm", w, h, rgb)
  } else if f == 220usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_220.ppm", w, h, rgb)
  } else if f == 221usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_221.ppm", w, h, rgb)
  } else if f == 222usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_222.ppm", w, h, rgb)
  } else if f == 223usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_223.ppm", w, h, rgb)
  } else if f == 224usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_224.ppm", w, h, rgb)
  } else if f == 225usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_225.ppm", w, h, rgb)
  } else if f == 226usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_226.ppm", w, h, rgb)
  } else if f == 227usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_227.ppm", w, h, rgb)
  } else if f == 228usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_228.ppm", w, h, rgb)
  } else if f == 229usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_229.ppm", w, h, rgb)
  } else if f == 230usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_230.ppm", w, h, rgb)
  } else if f == 231usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_231.ppm", w, h, rgb)
  } else if f == 232usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_232.ppm", w, h, rgb)
  } else if f == 233usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_233.ppm", w, h, rgb)
  } else if f == 234usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_234.ppm", w, h, rgb)
  } else if f == 235usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_235.ppm", w, h, rgb)
  } else if f == 236usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_236.ppm", w, h, rgb)
  } else if f == 237usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_237.ppm", w, h, rgb)
  } else if f == 238usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_238.ppm", w, h, rgb)
  } else if f == 239usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_239.ppm", w, h, rgb)
  } else if f == 240usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_240.ppm", w, h, rgb)
  } else if f == 241usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_241.ppm", w, h, rgb)
  } else if f == 242usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_242.ppm", w, h, rgb)
  } else if f == 243usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_243.ppm", w, h, rgb)
  } else if f == 244usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_244.ppm", w, h, rgb)
  } else if f == 245usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_245.ppm", w, h, rgb)
  } else if f == 246usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_246.ppm", w, h, rgb)
  } else if f == 247usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_247.ppm", w, h, rgb)
  } else if f == 248usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_248.ppm", w, h, rgb)
  } else if f == 249usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_249.ppm", w, h, rgb)
  } else if f == 250usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_250.ppm", w, h, rgb)
  } else if f == 251usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_251.ppm", w, h, rgb)
  } else if f == 252usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_252.ppm", w, h, rgb)
  } else if f == 253usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_253.ppm", w, h, rgb)
  } else if f == 254usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_254.ppm", w, h, rgb)
  } else if f == 255usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_255.ppm", w, h, rgb)
  } else if f == 256usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_256.ppm", w, h, rgb)
  } else if f == 257usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_257.ppm", w, h, rgb)
  } else if f == 258usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_258.ppm", w, h, rgb)
  } else if f == 259usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_259.ppm", w, h, rgb)
  } else if f == 260usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_260.ppm", w, h, rgb)
  } else if f == 261usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_261.ppm", w, h, rgb)
  } else if f == 262usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_262.ppm", w, h, rgb)
  } else if f == 263usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_263.ppm", w, h, rgb)
  } else if f == 264usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_264.ppm", w, h, rgb)
  } else if f == 265usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_265.ppm", w, h, rgb)
  } else if f == 266usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_266.ppm", w, h, rgb)
  } else if f == 267usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_267.ppm", w, h, rgb)
  } else if f == 268usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_268.ppm", w, h, rgb)
  } else if f == 269usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_269.ppm", w, h, rgb)
  } else if f == 270usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_270.ppm", w, h, rgb)
  } else if f == 271usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_271.ppm", w, h, rgb)
  } else if f == 272usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_272.ppm", w, h, rgb)
  } else if f == 273usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_273.ppm", w, h, rgb)
  } else if f == 274usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_274.ppm", w, h, rgb)
  } else if f == 275usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_275.ppm", w, h, rgb)
  } else if f == 276usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_276.ppm", w, h, rgb)
  } else if f == 277usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_277.ppm", w, h, rgb)
  } else if f == 278usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_278.ppm", w, h, rgb)
  } else if f == 279usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_279.ppm", w, h, rgb)
  } else if f == 280usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_280.ppm", w, h, rgb)
  } else if f == 281usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_281.ppm", w, h, rgb)
  } else if f == 282usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_282.ppm", w, h, rgb)
  } else if f == 283usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_283.ppm", w, h, rgb)
  } else if f == 284usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_284.ppm", w, h, rgb)
  } else if f == 285usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_285.ppm", w, h, rgb)
  } else if f == 286usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_286.ppm", w, h, rgb)
  } else if f == 287usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_287.ppm", w, h, rgb)
  } else if f == 288usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_288.ppm", w, h, rgb)
  } else if f == 289usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_289.ppm", w, h, rgb)
  } else if f == 290usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_290.ppm", w, h, rgb)
  } else if f == 291usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_291.ppm", w, h, rgb)
  } else if f == 292usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_292.ppm", w, h, rgb)
  } else if f == 293usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_293.ppm", w, h, rgb)
  } else if f == 294usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_294.ppm", w, h, rgb)
  } else if f == 295usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_295.ppm", w, h, rgb)
  } else if f == 296usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_296.ppm", w, h, rgb)
  } else if f == 297usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_297.ppm", w, h, rgb)
  } else if f == 298usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_298.ppm", w, h, rgb)
  } else if f == 299usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_299.ppm", w, h, rgb)
  } else if f == 300usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_300.ppm", w, h, rgb)
  } else if f == 301usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_301.ppm", w, h, rgb)
  } else if f == 302usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_302.ppm", w, h, rgb)
  } else if f == 303usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_303.ppm", w, h, rgb)
  } else if f == 304usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_304.ppm", w, h, rgb)
  } else if f == 305usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_305.ppm", w, h, rgb)
  } else if f == 306usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_306.ppm", w, h, rgb)
  } else if f == 307usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_307.ppm", w, h, rgb)
  } else if f == 308usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_308.ppm", w, h, rgb)
  } else if f == 309usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_309.ppm", w, h, rgb)
  } else if f == 310usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_310.ppm", w, h, rgb)
  } else if f == 311usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_311.ppm", w, h, rgb)
  } else if f == 312usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_312.ppm", w, h, rgb)
  } else if f == 313usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_313.ppm", w, h, rgb)
  } else if f == 314usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_314.ppm", w, h, rgb)
  } else if f == 315usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_315.ppm", w, h, rgb)
  } else if f == 316usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_316.ppm", w, h, rgb)
  } else if f == 317usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_317.ppm", w, h, rgb)
  } else if f == 318usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_318.ppm", w, h, rgb)
  } else if f == 319usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_319.ppm", w, h, rgb)
  } else if f == 320usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_320.ppm", w, h, rgb)
  } else if f == 321usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_321.ppm", w, h, rgb)
  } else if f == 322usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_322.ppm", w, h, rgb)
  } else if f == 323usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_323.ppm", w, h, rgb)
  } else if f == 324usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_324.ppm", w, h, rgb)
  } else if f == 325usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_325.ppm", w, h, rgb)
  } else if f == 326usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_326.ppm", w, h, rgb)
  } else if f == 327usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_327.ppm", w, h, rgb)
  } else if f == 328usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_328.ppm", w, h, rgb)
  } else if f == 329usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_329.ppm", w, h, rgb)
  } else if f == 330usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_330.ppm", w, h, rgb)
  } else if f == 331usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_331.ppm", w, h, rgb)
  } else if f == 332usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_332.ppm", w, h, rgb)
  } else if f == 333usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_333.ppm", w, h, rgb)
  } else if f == 334usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_334.ppm", w, h, rgb)
  } else if f == 335usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_335.ppm", w, h, rgb)
  } else if f == 336usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_336.ppm", w, h, rgb)
  } else if f == 337usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_337.ppm", w, h, rgb)
  } else if f == 338usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_338.ppm", w, h, rgb)
  } else if f == 339usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_339.ppm", w, h, rgb)
  } else if f == 340usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_340.ppm", w, h, rgb)
  } else if f == 341usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_341.ppm", w, h, rgb)
  } else if f == 342usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_342.ppm", w, h, rgb)
  } else if f == 343usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_343.ppm", w, h, rgb)
  } else if f == 344usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_344.ppm", w, h, rgb)
  } else if f == 345usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_345.ppm", w, h, rgb)
  } else if f == 346usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_346.ppm", w, h, rgb)
  } else if f == 347usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_347.ppm", w, h, rgb)
  } else if f == 348usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_348.ppm", w, h, rgb)
  } else if f == 349usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_349.ppm", w, h, rgb)
  } else if f == 350usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_350.ppm", w, h, rgb)
  } else if f == 351usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_351.ppm", w, h, rgb)
  } else if f == 352usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_352.ppm", w, h, rgb)
  } else if f == 353usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_353.ppm", w, h, rgb)
  } else if f == 354usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_354.ppm", w, h, rgb)
  } else if f == 355usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_355.ppm", w, h, rgb)
  } else if f == 356usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_356.ppm", w, h, rgb)
  } else if f == 357usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_357.ppm", w, h, rgb)
  } else if f == 358usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_358.ppm", w, h, rgb)
  } else if f == 359usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_359.ppm", w, h, rgb)
  } else if f == 360usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_360.ppm", w, h, rgb)
  } else if f == 361usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_361.ppm", w, h, rgb)
  } else if f == 362usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_362.ppm", w, h, rgb)
  } else if f == 363usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_363.ppm", w, h, rgb)
  } else if f == 364usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_364.ppm", w, h, rgb)
  } else if f == 365usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_365.ppm", w, h, rgb)
  } else if f == 366usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_366.ppm", w, h, rgb)
  } else if f == 367usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_367.ppm", w, h, rgb)
  } else if f == 368usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_368.ppm", w, h, rgb)
  } else if f == 369usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_369.ppm", w, h, rgb)
  } else if f == 370usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_370.ppm", w, h, rgb)
  } else if f == 371usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_371.ppm", w, h, rgb)
  } else if f == 372usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_372.ppm", w, h, rgb)
  } else if f == 373usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_373.ppm", w, h, rgb)
  } else if f == 374usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_374.ppm", w, h, rgb)
  } else if f == 375usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_375.ppm", w, h, rgb)
  } else if f == 376usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_376.ppm", w, h, rgb)
  } else if f == 377usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_377.ppm", w, h, rgb)
  } else if f == 378usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_378.ppm", w, h, rgb)
  } else if f == 379usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_379.ppm", w, h, rgb)
  } else if f == 380usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_380.ppm", w, h, rgb)
  } else if f == 381usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_381.ppm", w, h, rgb)
  } else if f == 382usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_382.ppm", w, h, rgb)
  } else if f == 383usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_383.ppm", w, h, rgb)
  } else if f == 384usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_384.ppm", w, h, rgb)
  } else if f == 385usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_385.ppm", w, h, rgb)
  } else if f == 386usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_386.ppm", w, h, rgb)
  } else if f == 387usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_387.ppm", w, h, rgb)
  } else if f == 388usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_388.ppm", w, h, rgb)
  } else if f == 389usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_389.ppm", w, h, rgb)
  } else if f == 390usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_390.ppm", w, h, rgb)
  } else if f == 391usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_391.ppm", w, h, rgb)
  } else if f == 392usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_392.ppm", w, h, rgb)
  } else if f == 393usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_393.ppm", w, h, rgb)
  } else if f == 394usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_394.ppm", w, h, rgb)
  } else if f == 395usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_395.ppm", w, h, rgb)
  } else if f == 396usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_396.ppm", w, h, rgb)
  } else if f == 397usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_397.ppm", w, h, rgb)
  } else if f == 398usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_398.ppm", w, h, rgb)
  } else if f == 399usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_399.ppm", w, h, rgb)
  } else if f == 400usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_400.ppm", w, h, rgb)
  } else if f == 401usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_401.ppm", w, h, rgb)
  } else if f == 402usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_402.ppm", w, h, rgb)
  } else if f == 403usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_403.ppm", w, h, rgb)
  } else if f == 404usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_404.ppm", w, h, rgb)
  } else if f == 405usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_405.ppm", w, h, rgb)
  } else if f == 406usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_406.ppm", w, h, rgb)
  } else if f == 407usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_407.ppm", w, h, rgb)
  } else if f == 408usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_408.ppm", w, h, rgb)
  } else if f == 409usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_409.ppm", w, h, rgb)
  } else if f == 410usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_410.ppm", w, h, rgb)
  } else if f == 411usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_411.ppm", w, h, rgb)
  } else if f == 412usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_412.ppm", w, h, rgb)
  } else if f == 413usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_413.ppm", w, h, rgb)
  } else if f == 414usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_414.ppm", w, h, rgb)
  } else if f == 415usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_415.ppm", w, h, rgb)
  } else if f == 416usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_416.ppm", w, h, rgb)
  } else if f == 417usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_417.ppm", w, h, rgb)
  } else if f == 418usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_418.ppm", w, h, rgb)
  } else if f == 419usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_419.ppm", w, h, rgb)
  } else if f == 420usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_420.ppm", w, h, rgb)
  } else if f == 421usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_421.ppm", w, h, rgb)
  } else if f == 422usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_422.ppm", w, h, rgb)
  } else if f == 423usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_423.ppm", w, h, rgb)
  } else if f == 424usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_424.ppm", w, h, rgb)
  } else if f == 425usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_425.ppm", w, h, rgb)
  } else if f == 426usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_426.ppm", w, h, rgb)
  } else if f == 427usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_427.ppm", w, h, rgb)
  } else if f == 428usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_428.ppm", w, h, rgb)
  } else if f == 429usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_429.ppm", w, h, rgb)
  } else if f == 430usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_430.ppm", w, h, rgb)
  } else if f == 431usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_431.ppm", w, h, rgb)
  } else if f == 432usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_432.ppm", w, h, rgb)
  } else if f == 433usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_433.ppm", w, h, rgb)
  } else if f == 434usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_434.ppm", w, h, rgb)
  } else if f == 435usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_435.ppm", w, h, rgb)
  } else if f == 436usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_436.ppm", w, h, rgb)
  } else if f == 437usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_437.ppm", w, h, rgb)
  } else if f == 438usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_438.ppm", w, h, rgb)
  } else if f == 439usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_439.ppm", w, h, rgb)
  } else if f == 440usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_440.ppm", w, h, rgb)
  } else if f == 441usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_441.ppm", w, h, rgb)
  } else if f == 442usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_442.ppm", w, h, rgb)
  } else if f == 443usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_443.ppm", w, h, rgb)
  } else if f == 444usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_444.ppm", w, h, rgb)
  } else if f == 445usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_445.ppm", w, h, rgb)
  } else if f == 446usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_446.ppm", w, h, rgb)
  } else if f == 447usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_447.ppm", w, h, rgb)
  } else if f == 448usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_448.ppm", w, h, rgb)
  } else if f == 449usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_449.ppm", w, h, rgb)
  } else if f == 450usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_450.ppm", w, h, rgb)
  } else if f == 451usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_451.ppm", w, h, rgb)
  } else if f == 452usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_452.ppm", w, h, rgb)
  } else if f == 453usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_453.ppm", w, h, rgb)
  } else if f == 454usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_454.ppm", w, h, rgb)
  } else if f == 455usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_455.ppm", w, h, rgb)
  } else if f == 456usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_456.ppm", w, h, rgb)
  } else if f == 457usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_457.ppm", w, h, rgb)
  } else if f == 458usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_458.ppm", w, h, rgb)
  } else if f == 459usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_459.ppm", w, h, rgb)
  } else if f == 460usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_460.ppm", w, h, rgb)
  } else if f == 461usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_461.ppm", w, h, rgb)
  } else if f == 462usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_462.ppm", w, h, rgb)
  } else if f == 463usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_463.ppm", w, h, rgb)
  } else if f == 464usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_464.ppm", w, h, rgb)
  } else if f == 465usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_465.ppm", w, h, rgb)
  } else if f == 466usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_466.ppm", w, h, rgb)
  } else if f == 467usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_467.ppm", w, h, rgb)
  } else if f == 468usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_468.ppm", w, h, rgb)
  } else if f == 469usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_469.ppm", w, h, rgb)
  } else if f == 470usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_470.ppm", w, h, rgb)
  } else if f == 471usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_471.ppm", w, h, rgb)
  } else if f == 472usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_472.ppm", w, h, rgb)
  } else if f == 473usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_473.ppm", w, h, rgb)
  } else if f == 474usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_474.ppm", w, h, rgb)
  } else if f == 475usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_475.ppm", w, h, rgb)
  } else if f == 476usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_476.ppm", w, h, rgb)
  } else if f == 477usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_477.ppm", w, h, rgb)
  } else if f == 478usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_478.ppm", w, h, rgb)
  } else if f == 479usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_479.ppm", w, h, rgb)
  } else if f == 480usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_480.ppm", w, h, rgb)
  } else if f == 481usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_481.ppm", w, h, rgb)
  } else if f == 482usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_482.ppm", w, h, rgb)
  } else if f == 483usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_483.ppm", w, h, rgb)
  } else if f == 484usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_484.ppm", w, h, rgb)
  } else if f == 485usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_485.ppm", w, h, rgb)
  } else if f == 486usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_486.ppm", w, h, rgb)
  } else if f == 487usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_487.ppm", w, h, rgb)
  } else if f == 488usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_488.ppm", w, h, rgb)
  } else if f == 489usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_489.ppm", w, h, rgb)
  } else if f == 490usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_490.ppm", w, h, rgb)
  } else if f == 491usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_491.ppm", w, h, rgb)
  } else if f == 492usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_492.ppm", w, h, rgb)
  } else if f == 493usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_493.ppm", w, h, rgb)
  } else if f == 494usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_494.ppm", w, h, rgb)
  } else if f == 495usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_495.ppm", w, h, rgb)
  } else if f == 496usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_496.ppm", w, h, rgb)
  } else if f == 497usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_497.ppm", w, h, rgb)
  } else if f == 498usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_498.ppm", w, h, rgb)
  } else if f == 499usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_499.ppm", w, h, rgb)
  } else if f == 500usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_500.ppm", w, h, rgb)
  } else if f == 501usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_501.ppm", w, h, rgb)
  } else if f == 502usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_502.ppm", w, h, rgb)
  } else if f == 503usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_503.ppm", w, h, rgb)
  } else if f == 504usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_504.ppm", w, h, rgb)
  } else if f == 505usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_505.ppm", w, h, rgb)
  } else if f == 506usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_506.ppm", w, h, rgb)
  } else if f == 507usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_507.ppm", w, h, rgb)
  } else if f == 508usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_508.ppm", w, h, rgb)
  } else if f == 509usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_509.ppm", w, h, rgb)
  } else if f == 510usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_510.ppm", w, h, rgb)
  } else if f == 511usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_511.ppm", w, h, rgb)
  } else if f == 512usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_512.ppm", w, h, rgb)
  } else if f == 513usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_513.ppm", w, h, rgb)
  } else if f == 514usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_514.ppm", w, h, rgb)
  } else if f == 515usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_515.ppm", w, h, rgb)
  } else if f == 516usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_516.ppm", w, h, rgb)
  } else if f == 517usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_517.ppm", w, h, rgb)
  } else if f == 518usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_518.ppm", w, h, rgb)
  } else if f == 519usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_519.ppm", w, h, rgb)
  } else if f == 520usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_520.ppm", w, h, rgb)
  } else if f == 521usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_521.ppm", w, h, rgb)
  } else if f == 522usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_522.ppm", w, h, rgb)
  } else if f == 523usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_523.ppm", w, h, rgb)
  } else if f == 524usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_524.ppm", w, h, rgb)
  } else if f == 525usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_525.ppm", w, h, rgb)
  } else if f == 526usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_526.ppm", w, h, rgb)
  } else if f == 527usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_527.ppm", w, h, rgb)
  } else if f == 528usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_528.ppm", w, h, rgb)
  } else if f == 529usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_529.ppm", w, h, rgb)
  } else if f == 530usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_530.ppm", w, h, rgb)
  } else if f == 531usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_531.ppm", w, h, rgb)
  } else if f == 532usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_532.ppm", w, h, rgb)
  } else if f == 533usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_533.ppm", w, h, rgb)
  } else if f == 534usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_534.ppm", w, h, rgb)
  } else if f == 535usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_535.ppm", w, h, rgb)
  } else if f == 536usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_536.ppm", w, h, rgb)
  } else if f == 537usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_537.ppm", w, h, rgb)
  } else if f == 538usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_538.ppm", w, h, rgb)
  } else if f == 539usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_539.ppm", w, h, rgb)
  } else if f == 540usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_540.ppm", w, h, rgb)
  } else if f == 541usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_541.ppm", w, h, rgb)
  } else if f == 542usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_542.ppm", w, h, rgb)
  } else if f == 543usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_543.ppm", w, h, rgb)
  } else if f == 544usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_544.ppm", w, h, rgb)
  } else if f == 545usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_545.ppm", w, h, rgb)
  } else if f == 546usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_546.ppm", w, h, rgb)
  } else if f == 547usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_547.ppm", w, h, rgb)
  } else if f == 548usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_548.ppm", w, h, rgb)
  } else if f == 549usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_549.ppm", w, h, rgb)
  } else if f == 550usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_550.ppm", w, h, rgb)
  } else if f == 551usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_551.ppm", w, h, rgb)
  } else if f == 552usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_552.ppm", w, h, rgb)
  } else if f == 553usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_553.ppm", w, h, rgb)
  } else if f == 554usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_554.ppm", w, h, rgb)
  } else if f == 555usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_555.ppm", w, h, rgb)
  } else if f == 556usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_556.ppm", w, h, rgb)
  } else if f == 557usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_557.ppm", w, h, rgb)
  } else if f == 558usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_558.ppm", w, h, rgb)
  } else if f == 559usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_559.ppm", w, h, rgb)
  } else if f == 560usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_560.ppm", w, h, rgb)
  } else if f == 561usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_561.ppm", w, h, rgb)
  } else if f == 562usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_562.ppm", w, h, rgb)
  } else if f == 563usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_563.ppm", w, h, rgb)
  } else if f == 564usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_564.ppm", w, h, rgb)
  } else if f == 565usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_565.ppm", w, h, rgb)
  } else if f == 566usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_566.ppm", w, h, rgb)
  } else if f == 567usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_567.ppm", w, h, rgb)
  } else if f == 568usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_568.ppm", w, h, rgb)
  } else if f == 569usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_569.ppm", w, h, rgb)
  } else if f == 570usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_570.ppm", w, h, rgb)
  } else if f == 571usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_571.ppm", w, h, rgb)
  } else if f == 572usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_572.ppm", w, h, rgb)
  } else if f == 573usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_573.ppm", w, h, rgb)
  } else if f == 574usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_574.ppm", w, h, rgb)
  } else if f == 575usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_575.ppm", w, h, rgb)
  } else if f == 576usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_576.ppm", w, h, rgb)
  } else if f == 577usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_577.ppm", w, h, rgb)
  } else if f == 578usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_578.ppm", w, h, rgb)
  } else if f == 579usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_579.ppm", w, h, rgb)
  } else if f == 580usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_580.ppm", w, h, rgb)
  } else if f == 581usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_581.ppm", w, h, rgb)
  } else if f == 582usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_582.ppm", w, h, rgb)
  } else if f == 583usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_583.ppm", w, h, rgb)
  } else if f == 584usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_584.ppm", w, h, rgb)
  } else if f == 585usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_585.ppm", w, h, rgb)
  } else if f == 586usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_586.ppm", w, h, rgb)
  } else if f == 587usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_587.ppm", w, h, rgb)
  } else if f == 588usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_588.ppm", w, h, rgb)
  } else if f == 589usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_589.ppm", w, h, rgb)
  } else if f == 590usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_590.ppm", w, h, rgb)
  } else if f == 591usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_591.ppm", w, h, rgb)
  } else if f == 592usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_592.ppm", w, h, rgb)
  } else if f == 593usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_593.ppm", w, h, rgb)
  } else if f == 594usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_594.ppm", w, h, rgb)
  } else if f == 595usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_595.ppm", w, h, rgb)
  } else if f == 596usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_596.ppm", w, h, rgb)
  } else if f == 597usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_597.ppm", w, h, rgb)
  } else if f == 598usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_598.ppm", w, h, rgb)
  } else if f == 599usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_599.ppm", w, h, rgb)
  } else if f == 600usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_600.ppm", w, h, rgb)
  } else if f == 601usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_601.ppm", w, h, rgb)
  } else if f == 602usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_602.ppm", w, h, rgb)
  } else if f == 603usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_603.ppm", w, h, rgb)
  } else if f == 604usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_604.ppm", w, h, rgb)
  } else if f == 605usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_605.ppm", w, h, rgb)
  } else if f == 606usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_606.ppm", w, h, rgb)
  } else if f == 607usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_607.ppm", w, h, rgb)
  } else if f == 608usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_608.ppm", w, h, rgb)
  } else if f == 609usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_609.ppm", w, h, rgb)
  } else if f == 610usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_610.ppm", w, h, rgb)
  } else if f == 611usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_611.ppm", w, h, rgb)
  } else if f == 612usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_612.ppm", w, h, rgb)
  } else if f == 613usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_613.ppm", w, h, rgb)
  } else if f == 614usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_614.ppm", w, h, rgb)
  } else if f == 615usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_615.ppm", w, h, rgb)
  } else if f == 616usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_616.ppm", w, h, rgb)
  } else if f == 617usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_617.ppm", w, h, rgb)
  } else if f == 618usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_618.ppm", w, h, rgb)
  } else if f == 619usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_619.ppm", w, h, rgb)
  } else if f == 620usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_620.ppm", w, h, rgb)
  } else if f == 621usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_621.ppm", w, h, rgb)
  } else if f == 622usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_622.ppm", w, h, rgb)
  } else if f == 623usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_623.ppm", w, h, rgb)
  } else if f == 624usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_624.ppm", w, h, rgb)
  } else if f == 625usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_625.ppm", w, h, rgb)
  } else if f == 626usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_626.ppm", w, h, rgb)
  } else if f == 627usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_627.ppm", w, h, rgb)
  } else if f == 628usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_628.ppm", w, h, rgb)
  } else if f == 629usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_629.ppm", w, h, rgb)
  } else if f == 630usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_630.ppm", w, h, rgb)
  } else if f == 631usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_631.ppm", w, h, rgb)
  } else if f == 632usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_632.ppm", w, h, rgb)
  } else if f == 633usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_633.ppm", w, h, rgb)
  } else if f == 634usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_634.ppm", w, h, rgb)
  } else if f == 635usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_635.ppm", w, h, rgb)
  } else if f == 636usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_636.ppm", w, h, rgb)
  } else if f == 637usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_637.ppm", w, h, rgb)
  } else if f == 638usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_638.ppm", w, h, rgb)
  } else if f == 639usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_639.ppm", w, h, rgb)
  } else if f == 640usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_640.ppm", w, h, rgb)
  } else if f == 641usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_641.ppm", w, h, rgb)
  } else if f == 642usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_642.ppm", w, h, rgb)
  } else if f == 643usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_643.ppm", w, h, rgb)
  } else if f == 644usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_644.ppm", w, h, rgb)
  } else if f == 645usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_645.ppm", w, h, rgb)
  } else if f == 646usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_646.ppm", w, h, rgb)
  } else if f == 647usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_647.ppm", w, h, rgb)
  } else if f == 648usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_648.ppm", w, h, rgb)
  } else if f == 649usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_649.ppm", w, h, rgb)
  } else if f == 650usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_650.ppm", w, h, rgb)
  } else if f == 651usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_651.ppm", w, h, rgb)
  } else if f == 652usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_652.ppm", w, h, rgb)
  } else if f == 653usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_653.ppm", w, h, rgb)
  } else if f == 654usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_654.ppm", w, h, rgb)
  } else if f == 655usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_655.ppm", w, h, rgb)
  } else if f == 656usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_656.ppm", w, h, rgb)
  } else if f == 657usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_657.ppm", w, h, rgb)
  } else if f == 658usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_658.ppm", w, h, rgb)
  } else if f == 659usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_659.ppm", w, h, rgb)
  } else if f == 660usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_660.ppm", w, h, rgb)
  } else if f == 661usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_661.ppm", w, h, rgb)
  } else if f == 662usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_662.ppm", w, h, rgb)
  } else if f == 663usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_663.ppm", w, h, rgb)
  } else if f == 664usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_664.ppm", w, h, rgb)
  } else if f == 665usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_665.ppm", w, h, rgb)
  } else if f == 666usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_666.ppm", w, h, rgb)
  } else if f == 667usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_667.ppm", w, h, rgb)
  } else if f == 668usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_668.ppm", w, h, rgb)
  } else if f == 669usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_669.ppm", w, h, rgb)
  } else if f == 670usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_670.ppm", w, h, rgb)
  } else if f == 671usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_671.ppm", w, h, rgb)
  } else if f == 672usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_672.ppm", w, h, rgb)
  } else if f == 673usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_673.ppm", w, h, rgb)
  } else if f == 674usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_674.ppm", w, h, rgb)
  } else if f == 675usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_675.ppm", w, h, rgb)
  } else if f == 676usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_676.ppm", w, h, rgb)
  } else if f == 677usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_677.ppm", w, h, rgb)
  } else if f == 678usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_678.ppm", w, h, rgb)
  } else if f == 679usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_679.ppm", w, h, rgb)
  } else if f == 680usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_680.ppm", w, h, rgb)
  } else if f == 681usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_681.ppm", w, h, rgb)
  } else if f == 682usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_682.ppm", w, h, rgb)
  } else if f == 683usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_683.ppm", w, h, rgb)
  } else if f == 684usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_684.ppm", w, h, rgb)
  } else if f == 685usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_685.ppm", w, h, rgb)
  } else if f == 686usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_686.ppm", w, h, rgb)
  } else if f == 687usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_687.ppm", w, h, rgb)
  } else if f == 688usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_688.ppm", w, h, rgb)
  } else if f == 689usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_689.ppm", w, h, rgb)
  } else if f == 690usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_690.ppm", w, h, rgb)
  } else if f == 691usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_691.ppm", w, h, rgb)
  } else if f == 692usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_692.ppm", w, h, rgb)
  } else if f == 693usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_693.ppm", w, h, rgb)
  } else if f == 694usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_694.ppm", w, h, rgb)
  } else if f == 695usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_695.ppm", w, h, rgb)
  } else if f == 696usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_696.ppm", w, h, rgb)
  } else if f == 697usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_697.ppm", w, h, rgb)
  } else if f == 698usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_698.ppm", w, h, rgb)
  } else if f == 699usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_699.ppm", w, h, rgb)
  } else if f == 700usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_700.ppm", w, h, rgb)
  } else if f == 701usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_701.ppm", w, h, rgb)
  } else if f == 702usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_702.ppm", w, h, rgb)
  } else if f == 703usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_703.ppm", w, h, rgb)
  } else if f == 704usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_704.ppm", w, h, rgb)
  } else if f == 705usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_705.ppm", w, h, rgb)
  } else if f == 706usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_706.ppm", w, h, rgb)
  } else if f == 707usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_707.ppm", w, h, rgb)
  } else if f == 708usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_708.ppm", w, h, rgb)
  } else if f == 709usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_709.ppm", w, h, rgb)
  } else if f == 710usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_710.ppm", w, h, rgb)
  } else if f == 711usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_711.ppm", w, h, rgb)
  } else if f == 712usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_712.ppm", w, h, rgb)
  } else if f == 713usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_713.ppm", w, h, rgb)
  } else if f == 714usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_714.ppm", w, h, rgb)
  } else if f == 715usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_715.ppm", w, h, rgb)
  } else if f == 716usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_716.ppm", w, h, rgb)
  } else if f == 717usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_717.ppm", w, h, rgb)
  } else if f == 718usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_718.ppm", w, h, rgb)
  } else if f == 719usize {
    return write_ppm("../10_phasedrift_3d/frames_v2/f_719.ppm", w, h, rgb)
  }
  0i32
}

fn main() -> i32 {
  let w: usize = 1280usize
  let h: usize = 720usize
  region vid {
    let mut rgb = alloc<u8>(w * h * 3usize) in vid
    let mut zbuf = alloc<f32>(w * h) in vid
    // Render all 3 AI-synthesized worlds through the full Z-buffered 3D engine for the triptych
    render_3d_world(rgb, zbuf, w, h, 120usize, 0usize)
    let _v0: i32 = write_ppm("../10_phasedrift_3d/renders/variant_3d_0.ppm", w, h, rgb)
    render_3d_world(rgb, zbuf, w, h, 120usize, 1usize)
    let _v1: i32 = write_ppm("../10_phasedrift_3d/renders/variant_3d_1.ppm", w, h, rgb)
    render_3d_world(rgb, zbuf, w, h, 120usize, 2usize)
    let _v2: i32 = write_ppm("../10_phasedrift_3d/renders/variant_3d_2.ppm", w, h, rgb)
    let t0: u64 = now_ns()
    for f in 0usize..720usize {
      render_frame(rgb, zbuf, w, h, f)
      let _w: i32 = save_frame_ppm(f, w, h, rgb)
      if f == 450usize {
        let _wh: i32 = write_ppm("../10_phasedrift_3d/renders/phasedrift_3d_hero_v2.ppm", w, h, rgb)
      }
    }
    let t1: u64 = now_ns()
    let ms: f64 = (t1 - t0) as f64 / 1000000.0f64
    print_str("[PhaseDrift 3D v2] Rendered 720 frames (1280x720) in ms:")
    print_f64(ms)
  }
  0i32
}
