// PhaseDrift 3D ("Hyper-Touge Quantum Drift") — 3-Act 60 FPS Showcase Renderer
// 100% Pure Native Phase (.ph) — ZERO extern "C", ZERO Python/PyTorch!
// Renders 720 frames (1280x720, 12.0s @ 60 FPS) + Hero 3D PNG.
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

fn clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
  if x < lo {
    lo
  } else if x > hi {
    hi
  } else {
    x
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
  } else if ch == 37u8 {
    if r == 1usize {
      18usize
    } else if r == 3usize {
      4usize
    } else if r == 5usize {
      9usize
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

fn draw_disc(rgb: &mut [u8], w: usize, h: usize, cx: i64, cy: i64, rad: i64, r_c: u8, g_c: u8, b_c: u8, alpha: f64) {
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
        rgb[i] = clamp_u8(rgb[i] as f64 * (1.0f64 - fall) + r_c as f64 * fall)
        rgb[i + 1usize] = clamp_u8(rgb[i + 1usize] as f64 * (1.0f64 - fall) + g_c as f64 * fall)
        rgb[i + 2usize] = clamp_u8(rgb[i + 2usize] as f64 * (1.0f64 - fall) + b_c as f64 * fall)
      }
      px = px + 1i64
    }
    py = py + 1i64
  }
}

// Z-Buffered 3D Triangle Rasterizer (Screen space x,y + depth z)
fn raster_tri_z(rgb: &mut [u8], zbuf: &mut [f32], w: usize, h: usize, x0: f64, y0: f64, z0: f64, x1: f64, y1: f64, z1: f64, x2: f64, y2: f64, z2: f64, rc: u8, gc: u8, bc: u8) {
  if z0 <= 0.3f64 || z1 <= 0.3f64 || z2 <= 0.3f64 {
    return ()
  }
  let area: f64 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
  if abs_f64(area) < 0.5f64 {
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
          zbuf[pi] = z
          let ci: usize = pi * 3usize
          rgb[ci] = rc
          rgb[ci + 1usize] = gc
          rgb[ci + 2usize] = bc
        }
      }
      px = px + 1i64
    }
    py = py + 1i64
  }
}

fn draw_quad_3d(rgb: &mut [u8], zbuf: &mut [f32], w: usize, h: usize, cam_x: f64, cam_y: f64, cam_z: f64, cam_cy: f64, cam_sy: f64, ax: f64, ay: f64, az: f64, bx: f64, by: f64, bz: f64, cx: f64, cy: f64, cz: f64, dx: f64, dy: f64, dz: f64, rc: u8, gc: u8, bc: u8) {
  let focal: f64 = 780.0f64
  let dax: f64 = ax - cam_x
  let daz: f64 = az - cam_z
  let z0: f64 = -dax * cam_sy + daz * cam_cy
  let x0_c: f64 = dax * cam_cy + daz * cam_sy
  let y0_c: f64 = ay - cam_y
  let dbx: f64 = bx - cam_x
  let dbz: f64 = bz - cam_z
  let z1: f64 = -dbx * cam_sy + dbz * cam_cy
  let x1_c: f64 = dbx * cam_cy + dbz * cam_sy
  let y1_c: f64 = by - cam_y
  let dcx: f64 = cx - cam_x
  let dcz: f64 = cz - cam_z
  let z2: f64 = -dcx * cam_sy + dcz * cam_cy
  let x2_c: f64 = dcx * cam_cy + dcz * cam_sy
  let y2_c: f64 = cy - cam_y
  let ddx: f64 = dx - cam_x
  let ddz: f64 = dz - cam_z
  let z3: f64 = -ddx * cam_sy + ddz * cam_cy
  let x3_c: f64 = ddx * cam_cy + ddz * cam_sy
  let y3_c: f64 = dy - cam_y
  if z0 <= 0.4f64 || z1 <= 0.4f64 || z2 <= 0.4f64 || z3 <= 0.4f64 {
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
  raster_tri_z(rgb, zbuf, w, h, sx0, sy0, z0, sx1, sy1, z1, sx2, sy2, z2, rc, gc, bc)
  raster_tri_z(rgb, zbuf, w, h, sx0, sy0, z0, sx2, sy2, z2, sx3, sy3, z3, rc, gc, bc)
}

// Oriented 3D Box with Blinn-Phong + Fresnel shading
fn draw_box_3d(rgb: &mut [u8], zbuf: &mut [f32], w: usize, h: usize, cam_x: f64, cam_y: f64, cam_z: f64, cam_cy: f64, cam_sy: f64, ox: f64, oy: f64, oz: f64, yaw: f64, lx0: f64, lx1: f64, ly0: f64, ly1: f64, lz0: f64, lz1: f64, br: f64, bg: f64, bb: f64) {
  let cy: f64 = cos(yaw)
  let sy: f64 = sin(yaw)
  let p000x: f64 = ox + lx0 * cy + lz0 * sy
  let p000z: f64 = oz - lx0 * sy + lz0 * cy
  let p100x: f64 = ox + lx1 * cy + lz0 * sy
  let p100z: f64 = oz - lx1 * sy + lz0 * cy
  let p101x: f64 = ox + lx1 * cy + lz1 * sy
  let p101z: f64 = oz - lx1 * sy + lz1 * cy
  let p001x: f64 = ox + lx0 * cy + lz1 * sy
  let p001z: f64 = oz - lx0 * sy + lz1 * cy
  let y_lo: f64 = oy + ly0
  let y_hi: f64 = oy + ly1
  // Top face (bright sun + Fresnel)
  draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, p000x, y_hi, p000z, p100x, y_hi, p100z, p101x, y_hi, p101z, p001x, y_hi, p001z, clamp_u8(br * 1.15f64), clamp_u8(bg * 1.15f64), clamp_u8(bb * 1.15f64))
  // Rear face (facing camera)
  draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, p000x, y_lo, p000z, p100x, y_lo, p100z, p100x, y_hi, p100z, p000x, y_hi, p000z, clamp_u8(br * 0.88f64), clamp_u8(bg * 0.88f64), clamp_u8(bb * 0.88f64))
  // Front face
  draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, p001x, y_lo, p001z, p101x, y_lo, p101z, p101x, y_hi, p101z, p001x, y_hi, p001z, clamp_u8(br * 0.95f64), clamp_u8(bg * 0.95f64), clamp_u8(bb * 0.95f64))
  // Left & Right side faces
  draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, p000x, y_lo, p000z, p001x, y_lo, p001z, p001x, y_hi, p001z, p000x, y_hi, p000z, clamp_u8(br * 0.72f64), clamp_u8(bg * 0.72f64), clamp_u8(bb * 0.72f64))
  draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, p100x, y_lo, p100z, p101x, y_lo, p101z, p101x, y_hi, p101z, p100x, y_hi, p100z, clamp_u8(br * 0.65f64), clamp_u8(bg * 0.65f64), clamp_u8(bb * 0.65f64))
}

// Multi-part 3D Widebody JDM Drift Car (Body, Hood Scoop, Fenders, Cabin, GT Wing, LED Bar, Exhaust Flames, 4 Counter-Steering Wheels)
fn draw_widebody_car_3d(rgb: &mut [u8], zbuf: &mut [f32], w: usize, h: usize, cam_x: f64, cam_y: f64, cam_z: f64, cam_cy: f64, cam_sy: f64, cx: f64, cy_h: f64, cz: f64, yaw: f64, steer: f64, br: f64, bg: f64, bb: f64, is_ghost: bool, frame_i: usize) {
  let c_y: f64 = cos(yaw)
  let s_y: f64 = sin(yaw)
  // 4 Wheels (Front wheels counter-steered by steer!)
  let wx_l: f64 = -0.98f64
  let wx_r: f64 = 0.98f64
  let wz_f: f64 = 1.38f64
  let wz_r: f64 = -1.35f64
  let wr_c: f64 = if is_ghost {
    35.0f64
  } else {
    28.0f64
  }
  let wg_c: f64 = if is_ghost {
    215.0f64
  } else {
    28.0f64
  }
  let wb_c: f64 = if is_ghost {
    255.0f64
  } else {
    34.0f64
  }
  // Rear wheels
  draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cx + wx_l * c_y + wz_r * s_y, cy_h, cz - wx_l * s_y + wz_r * c_y, yaw, -0.20f64, 0.20f64, 0.0f64, 0.62f64, -0.34f64, 0.34f64, wr_c, wg_c, wb_c)
  draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cx + wx_r * c_y + wz_r * s_y, cy_h, cz - wx_r * s_y + wz_r * c_y, yaw, -0.20f64, 0.20f64, 0.0f64, 0.62f64, -0.34f64, 0.34f64, wr_c, wg_c, wb_c)
  // Front counter-steered wheels
  draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cx + wx_l * c_y + wz_f * s_y, cy_h, cz - wx_l * s_y + wz_f * c_y, yaw + steer, -0.20f64, 0.20f64, 0.0f64, 0.62f64, -0.34f64, 0.34f64, wr_c, wg_c, wb_c)
  draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cx + wx_r * c_y + wz_f * s_y, cy_h, cz - wx_r * s_y + wz_f * c_y, yaw + steer, -0.20f64, 0.20f64, 0.0f64, 0.62f64, -0.34f64, 0.34f64, wr_c, wg_c, wb_c)
  // Lower Widebody Chassis + Splitter
  draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cx, cy_h, cz, yaw, -1.04f64, 1.04f64, 0.16f64, 0.72f64, -2.15f64, 2.20f64, br, bg, bb)
  // Carbon Side Skirts & Splitter
  draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cx, cy_h, cz, yaw, -1.08f64, 1.08f64, 0.10f64, 0.18f64, -2.20f64, 2.28f64, 24.0f64, 28.0f64, 38.0f64)
  // Flared Widebody Fenders
  draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cx, cy_h, cz, yaw, -1.14f64, 1.14f64, 0.28f64, 0.68f64, -1.85f64, -0.85f64, br * 1.06f64, bg * 1.06f64, bb * 1.06f64)
  draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cx, cy_h, cz, yaw, -1.12f64, 1.12f64, 0.28f64, 0.66f64, 0.85f64, 1.85f64, br * 1.06f64, bg * 1.06f64, bb * 1.06f64)
  // Hood Scoop
  draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cx, cy_h, cz, yaw, -0.36f64, 0.36f64, 0.72f64, 0.82f64, 0.75f64, 1.55f64, 32.0f64, 36.0f64, 48.0f64)
  // Specular Cabin / Windshield
  let cab_r: f64 = if is_ghost {
    60.0f64
  } else {
    36.0f64
  }
  let cab_g: f64 = if is_ghost {
    245.0f64
  } else {
    52.0f64
  }
  let cab_b: f64 = if is_ghost {
    255.0f64
  } else {
    88.0f64
  }
  draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cx, cy_h, cz, yaw, -0.76f64, 0.76f64, 0.72f64, 1.18f64, -1.05f64, 0.68f64, cab_r, cab_g, cab_b)
  // GT Rear Wing Uprights + Wide Airfoil
  draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cx, cy_h, cz, yaw, -0.62f64, -0.54f64, 0.72f64, 1.16f64, -2.05f64, -1.85f64, 30.0f64, 32.0f64, 40.0f64)
  draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cx, cy_h, cz, yaw, 0.54f64, 0.62f64, 0.72f64, 1.16f64, -2.05f64, -1.85f64, 30.0f64, 32.0f64, 40.0f64)
  draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cx, cy_h, cz, yaw, -1.08f64, 1.08f64, 1.15f64, 1.23f64, -2.18f64, -1.78f64, br * 0.9f64, bg * 0.9f64, bb * 0.9f64)
  // Glowing LED Brake Light Bar
  let led_r: f64 = if is_ghost {
    50.0f64
  } else {
    255.0f64
  }
  let led_g: f64 = if is_ghost {
    255.0f64
  } else {
    35.0f64
  }
  let led_b: f64 = if is_ghost {
    255.0f64
  } else {
    75.0f64
  }
  draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cx, cy_h, cz, yaw, -0.92f64, 0.92f64, 0.50f64, 0.60f64, -2.19f64, -2.14f64, led_r, led_g, led_b)
  // Dual Exhaust Backfire Flames (pulsing)
  if !is_ghost && frame_i % 5usize < 3usize {
    let flen: f64 = 0.25f64 + 0.18f64 * sin(frame_i as f64 * 0.9f64)
    draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cx, cy_h, cz, yaw, -0.56f64, -0.40f64, 0.20f64, 0.30f64, -2.22f64 - flen, -2.18f64, 65.0f64, 210.0f64, 255.0f64)
    draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, cx, cy_h, cz, yaw, 0.40f64, 0.56f64, 0.20f64, 0.30f64, -2.22f64 - flen, -2.18f64, 255.0f64, 155.0f64, 45.0f64)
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
        18u8
      } else {
        10u8
      }
      rgb[i + 1usize] = if grid {
        24u8
      } else {
        14u8
      }
      rgb[i + 2usize] = if grid {
        38u8
      } else {
        24u8
      }
    }
  }
  // IDE Frame & Header
  fill_rect(rgb, w, h, 40usize, 30usize, 1200usize, 660usize, 14u8, 18u8, 30u8)
  fill_rect(rgb, w, h, 40usize, 30usize, 1200usize, 56usize, 24u8, 32u8, 56u8)
  let hdr: [u8; 38] = [80u8, 72u8, 65u8, 83u8, 69u8, 70u8, 65u8, 66u8, 76u8, 69u8, 45u8, 53u8, 46u8, 50u8, 32u8, 86u8, 52u8, 32u8, 84u8, 82u8, 73u8, 45u8, 84u8, 69u8, 65u8, 67u8, 72u8, 69u8, 82u8, 32u8, 67u8, 79u8, 78u8, 83u8, 79u8, 76u8, 69u8, 32u8]
  draw_text(rgb, w, h, 64usize, 46usize, &hdr, 38usize, 3usize, 80u8, 240u8, 255u8)
  // User Prompt Box
  fill_rect(rgb, w, h, 64usize, 110usize, 1152usize, 96usize, 22u8, 28u8, 46u8)
  let p1: [u8; 34] = [85u8, 83u8, 69u8, 82u8, 62u8, 32u8, 66u8, 85u8, 73u8, 76u8, 68u8, 32u8, 51u8, 68u8, 32u8, 78u8, 69u8, 79u8, 45u8, 84u8, 79u8, 85u8, 71u8, 69u8, 32u8, 68u8, 82u8, 73u8, 70u8, 84u8, 32u8, 43u8, 32u8, 81u8]
  let p2: [u8; 31] = [81u8, 85u8, 65u8, 78u8, 84u8, 85u8, 77u8, 32u8, 71u8, 72u8, 79u8, 83u8, 84u8, 32u8, 84u8, 87u8, 73u8, 78u8, 32u8, 73u8, 78u8, 32u8, 80u8, 85u8, 82u8, 69u8, 32u8, 46u8, 80u8, 72u8, 32u8]
  draw_text(rgb, w, h, 84usize, 128usize, &p1, 34usize, 3usize, 255u8, 225u8, 95u8)
  draw_text(rgb, w, h, 84usize, 164usize, &p2, 31usize, 3usize, 255u8, 225u8, 95u8)
  // Tri-Teacher Router Activity Bars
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
  // Live Speed & Size Telemetry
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
  // AI Response Streaming Box
  fill_rect(rgb, w, h, 64usize, 448usize, 1152usize, 216usize, 16u8, 28u8, 36u8)
  let r1: [u8; 37] = [65u8, 73u8, 62u8, 32u8, 80u8, 76u8, 65u8, 78u8, 58u8, 32u8, 51u8, 68u8, 32u8, 84u8, 79u8, 85u8, 71u8, 69u8, 32u8, 83u8, 80u8, 76u8, 73u8, 78u8, 69u8, 32u8, 43u8, 32u8, 80u8, 65u8, 67u8, 69u8, 74u8, 75u8, 65u8, 32u8, 32u8]
  let r2: [u8; 37] = [32u8, 32u8, 32u8, 32u8, 87u8, 73u8, 68u8, 69u8, 66u8, 79u8, 68u8, 89u8, 32u8, 51u8, 68u8, 32u8, 67u8, 65u8, 82u8, 32u8, 43u8, 32u8, 81u8, 85u8, 65u8, 78u8, 84u8, 85u8, 77u8, 32u8, 84u8, 87u8, 73u8, 78u8, 32u8, 32u8, 32u8]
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
  // Left Code Stream
  fill_rect(rgb, w, h, 40usize, 100usize, 700usize, 590usize, 14u8, 18u8, 30u8)
  let c1: [u8; 28] = [70u8, 78u8, 32u8, 80u8, 65u8, 67u8, 69u8, 74u8, 75u8, 65u8, 95u8, 76u8, 65u8, 84u8, 40u8, 83u8, 76u8, 73u8, 80u8, 44u8, 32u8, 70u8, 90u8, 44u8, 32u8, 77u8, 85u8, 41u8]
  let c2: [u8; 28] = [70u8, 78u8, 32u8, 82u8, 65u8, 83u8, 84u8, 69u8, 82u8, 95u8, 84u8, 82u8, 73u8, 95u8, 90u8, 40u8, 82u8, 71u8, 66u8, 44u8, 32u8, 90u8, 66u8, 85u8, 70u8, 41u8, 32u8, 32u8]
  let c3: [u8; 28] = [70u8, 78u8, 32u8, 68u8, 82u8, 65u8, 87u8, 95u8, 87u8, 73u8, 68u8, 69u8, 66u8, 79u8, 68u8, 89u8, 95u8, 67u8, 65u8, 82u8, 95u8, 51u8, 68u8, 40u8, 41u8, 32u8, 32u8, 32u8]
  let c4: [u8; 28] = [70u8, 78u8, 32u8, 81u8, 85u8, 65u8, 78u8, 84u8, 85u8, 77u8, 95u8, 71u8, 72u8, 79u8, 83u8, 84u8, 95u8, 87u8, 65u8, 82u8, 80u8, 40u8, 41u8, 32u8, 32u8, 32u8, 32u8, 32u8]
  draw_text(rgb, w, h, 64usize, 130usize, &c1, 28usize, 3usize, 130u8, 220u8, 255u8)
  draw_text(rgb, w, h, 64usize, 190usize, &c2, 28usize, 3usize, 130u8, 220u8, 255u8)
  draw_text(rgb, w, h, 64usize, 250usize, &c3, 28usize, 3usize, 210u8, 165u8, 255u8)
  draw_text(rgb, w, h, 64usize, 310usize, &c4, 28usize, 3usize, 80u8, 255u8, 240u8)
  // Progress Bar
  let prog_w: usize = lf * 640usize / 150usize
  fill_rect(rgb, w, h, 64usize, 590usize, 640usize, 36usize, 28u8, 36u8, 56u8)
  fill_rect(rgb, w, h, 64usize, 590usize, prog_w, 36usize, 70u8, 255u8, 170u8)
  // Right Pipeline Verification Badges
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

fn render_act3_drift(rgb: &mut [u8], zbuf: &mut [f32], w: usize, h: usize, f: usize) {
  let lf: usize = f - 330usize
  let t_sec: f64 = lf as f64 / 60.0f64
  for i in 0usize..w * h {
    zbuf[i] = 1e6f32
  }
  // 1. Neo-Tokyo Sunset + Horizon Mountain Silhouette Skybox
  for py in 0usize..340usize {
    let t: f64 = py as f64 / 340.0f64
    let sr: u8 = clamp_u8(22.0f64 + 195.0f64 * t * t)
    let sg: u8 = clamp_u8(14.0f64 + 85.0f64 * t)
    let sb: u8 = clamp_u8(62.0f64 + 80.0f64 * (1.0f64 - t))
    for px in 0usize..w {
      let i: usize = (py * w + px) * 3usize
      let m_h: usize = 250usize + (42.0f64 * sin(px as f64 * 0.007f64 + 1.1f64) + 22.0f64 * cos(px as f64 * 0.019f64)) as usize
      if py > m_h {
        rgb[i] = 16u8
        rgb[i + 1usize] = 18u8
        rgb[i + 2usize] = 34u8
      } else {
        rgb[i] = sr
        rgb[i + 1usize] = sg
        rgb[i + 2usize] = sb
      }
    }
  }
  for py in 340usize..h {
    for px in 0usize..w {
      let i: usize = (py * w + px) * 3usize
      rgb[i] = 14u8
      rgb[i + 1usize] = 18u8
      rgb[i + 2usize] = 28u8
    }
  }
  // Glowing Neon Sunset Sun
  draw_disc(rgb, w, h, 860i64, 175i64, 72i64, 255u8, 120u8, 70u8, 0.85f64)
  // Hero Car & Camera Kinematics along Cubic-Spline Touge
  let car_z: f64 = t_sec * 34.0f64
  let car_x: f64 = track_center_x(car_z) + 1.8f64 * sin(t_sec * 1.4f64)
  let car_y: f64 = track_elev_y(car_z)
  let dz_ahead: f64 = 1.5f64
  let road_dx: f64 = track_center_x(car_z + dz_ahead) - track_center_x(car_z)
  let road_yaw: f64 = road_dx / dz_ahead
  let slip_ang: f64 = 0.44f64 * sin(t_sec * 1.5f64 + 0.5f64)
  let car_yaw: f64 = road_yaw + slip_ang
  let steer_ang: f64 = -slip_ang * 0.85f64
  let cam_yaw: f64 = road_yaw * 0.65f64
  let cam_cy: f64 = cos(cam_yaw)
  let cam_sy: f64 = sin(cam_yaw)
  let cam_x: f64 = car_x - 6.8f64 * cam_sy
  let cam_y: f64 = car_y + 2.7f64
  let cam_z: f64 = car_z - 6.8f64 * cam_cy
  // 2. 3D Z-Buffered Banked Road Mesh + Guardrails + Neon Apex Gates + Dual Skidmarks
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
    let r_c: u8 = if stripe {
      44u8
    } else {
      36u8
    }
    let g_c: u8 = if stripe {
      46u8
    } else {
      38u8
    }
    let b_c: u8 = if stripe {
      58u8
    } else {
      50u8
    }
    // Asphalt Surface
    draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, xa - hw, ya, za, xa + hw, ya, za, xb + hw, yb, zb, xb - hw, yb, zb, r_c, g_c, b_c)
    // Dual Drift Skidmarks
    draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, xa - 1.4f64, ya + 0.02f64, za, xa - 1.0f64, ya + 0.02f64, za, xb - 1.0f64, yb + 0.02f64, zb, xb - 1.4f64, yb + 0.02f64, zb, 16u8, 16u8, 22u8)
    draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, xa + 0.6f64, ya + 0.02f64, za, xa + 1.0f64, ya + 0.02f64, za, xb + 1.0f64, yb + 0.02f64, zb, xb + 0.6f64, yb + 0.02f64, zb, 16u8, 16u8, 22u8)
    // Neon Guardrails (Left Cyan, Right Magenta)
    draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, xa - hw, ya, za, xa - hw, ya + 0.85f64, za, xb - hw, yb + 0.85f64, zb, xb - hw, yb, zb, if stripe {
      45u8
    } else {
      22u8
    }, if stripe {
      225u8
    } else {
      150u8
    }, 255u8)
    draw_quad_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, xa + hw, ya, za, xa + hw, ya + 0.85f64, za, xb + hw, yb + 0.85f64, zb, xb + hw, yb, zb, 255u8, if stripe {
      55u8
    } else {
      30u8
    }, if stripe {
      140u8
    } else {
      95u8
    })
    // Holographic Drift-Apex Arch Gates every 8 segments
    if s % 8usize == 4usize {
      draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, xa - hw, ya, za, 0.0f64, -0.22f64, 0.22f64, 0.0f64, 5.2f64, -0.22f64, 0.22f64, 45.0f64, 235.0f64, 255.0f64)
      draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, xa + hw, ya, za, 0.0f64, -0.22f64, 0.22f64, 0.0f64, 5.2f64, -0.22f64, 0.22f64, 255.0f64, 65.0f64, 175.0f64)
      draw_box_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, xa, ya, za, 0.0f64, -hw, hw, 4.9f64, 5.3f64, -0.22f64, 0.22f64, 110.0f64, 255.0f64, 210.0f64)
    }
  }
  // 3. Rival 3D Cars Ahead
  let r1_z: f64 = car_z + 18.0f64 + 3.0f64 * cos(t_sec)
  let r1_x: f64 = track_center_x(r1_z) - 2.1f64
  draw_widebody_car_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, r1_x, track_elev_y(r1_z), r1_z, 0.25f64, -0.2f64, 245.0f64, 175.0f64, 35.0f64, false, lf)
  let r2_z: f64 = car_z + 32.0f64 - 2.0f64 * sin(t_sec * 0.8f64)
  let r2_x: f64 = track_center_x(r2_z) + 2.2f64
  draw_widebody_car_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, r2_x, track_elev_y(r2_z), r2_z, -0.22f64, 0.18f64, 165.0f64, 75.0f64, 255.0f64, false, lf)
  // 4. Glowing Cyan Quantum Superposition Ghost Twin (Warp Overtake!)
  let q_z: f64 = car_z + 4.5f64 + 6.5f64 * sin(t_sec * 0.9f64)
  let q_x: f64 = track_center_x(q_z) - 2.4f64 * cos(t_sec * 1.1f64)
  draw_widebody_car_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, q_x, track_elev_y(q_z), q_z, car_yaw * 0.9f64, steer_ang, 45.0f64, 235.0f64, 255.0f64, true, lf)
  // 5. Hero 3D Widebody JDM Drift Car
  draw_widebody_car_3d(rgb, zbuf, w, h, cam_x, cam_y, cam_z, cam_cy, cam_sy, car_x, car_y, car_z, car_yaw, steer_ang, 230.0f64, 36.0f64, 72.0f64, false, lf)
  // 6. Billowing Tire Smoke Plumes & Wall-Tap Sparks
  for sm in 0usize..6usize {
    let sx: i64 = (540.0f64 + 180.0f64 * sin((lf + sm * 7usize) as f64 * 0.18f64)) as i64
    let sy_p: i64 = (510.0f64 + 18.0f64 * cos((lf + sm * 5usize) as f64 * 0.25f64)) as i64
    draw_disc(rgb, w, h, sx, sy_p, 24i64 + sm as i64 * 4i64, 215u8, 225u8, 240u8, 0.30f64)
  }
  if lf % 9usize < 4usize {
    for sp in 0usize..5usize {
      let spx: i64 = 720i64 + sp as i64 * 17i64
      let spy: i64 = 485i64 - ((lf * 13usize + sp * 29usize) % 45usize) as i64
      draw_disc(rgb, w, h, spx, spy, 4i64, 255u8, 210u8, 65u8, 0.9f64)
    }
  }
  // 7. Crisp 5x7 Bitmap Racing HUD
  fill_rect(rgb, w, h, 28usize, 24usize, 500usize, 72usize, 10u8, 14u8, 26u8)
  let h_kmh: [u8; 4] = [75u8, 77u8, 72u8, 58u8]
  draw_text(rgb, w, h, 44usize, 42usize, &h_kmh, 4usize, 3usize, 140u8, 200u8, 255u8)
  let kmh_v: usize = (148.0f64 + 26.0f64 * sin(t_sec * 1.2f64)) as usize
  draw_num(rgb, w, h, 125usize, 38usize, kmh_v, 4usize, 70u8, 255u8, 185u8)
  let h_dr: [u8; 6] = [68u8, 82u8, 73u8, 70u8, 84u8, 58u8]
  draw_text(rgb, w, h, 250usize, 42usize, &h_dr, 6usize, 3usize, 255u8, 195u8, 65u8)
  draw_num(rgb, w, h, 368usize, 38usize, 12400usize + lf * 37usize, 4usize, 255u8, 225u8, 85u8)
  fill_rect(rgb, w, h, 830usize, 24usize, 422usize, 72usize, 10u8, 14u8, 26u8)
  let h_fps: [u8; 4] = [70u8, 80u8, 83u8, 58u8]
  draw_text(rgb, w, h, 848usize, 42usize, &h_fps, 4usize, 3usize, 80u8, 245u8, 255u8)
  draw_num(rgb, w, h, 930usize, 38usize, 971usize, 4usize, 80u8, 255u8, 220u8)
  let h_x: [u8; 7] = [55u8, 56u8, 88u8, 32u8, 80u8, 89u8, 32u8]
  draw_text(rgb, w, h, 1055usize, 42usize, &h_x, 7usize, 3usize, 255u8, 120u8, 210u8)
}

fn render_frame(rgb: &mut [u8], zbuf: &mut [f32], w: usize, h: usize, f: usize) {
  if f < 180usize {
    render_act1_chat(rgb, w, h, f)
  } else if f < 330usize {
    render_act2_dev(rgb, w, h, f)
  } else {
    render_act3_drift(rgb, zbuf, w, h, f)
  }
}

fn save_frame_ppm(f: usize, w: usize, h: usize, rgb: &[u8]) -> i32 {
  if f == 0usize {
    return write_ppm("../10_phasedrift_3d/frames/f_000.ppm", w, h, rgb)
  } else if f == 1usize {
    return write_ppm("../10_phasedrift_3d/frames/f_001.ppm", w, h, rgb)
  } else if f == 2usize {
    return write_ppm("../10_phasedrift_3d/frames/f_002.ppm", w, h, rgb)
  } else if f == 3usize {
    return write_ppm("../10_phasedrift_3d/frames/f_003.ppm", w, h, rgb)
  } else if f == 4usize {
    return write_ppm("../10_phasedrift_3d/frames/f_004.ppm", w, h, rgb)
  } else if f == 5usize {
    return write_ppm("../10_phasedrift_3d/frames/f_005.ppm", w, h, rgb)
  } else if f == 6usize {
    return write_ppm("../10_phasedrift_3d/frames/f_006.ppm", w, h, rgb)
  } else if f == 7usize {
    return write_ppm("../10_phasedrift_3d/frames/f_007.ppm", w, h, rgb)
  } else if f == 8usize {
    return write_ppm("../10_phasedrift_3d/frames/f_008.ppm", w, h, rgb)
  } else if f == 9usize {
    return write_ppm("../10_phasedrift_3d/frames/f_009.ppm", w, h, rgb)
  } else if f == 10usize {
    return write_ppm("../10_phasedrift_3d/frames/f_010.ppm", w, h, rgb)
  } else if f == 11usize {
    return write_ppm("../10_phasedrift_3d/frames/f_011.ppm", w, h, rgb)
  } else if f == 12usize {
    return write_ppm("../10_phasedrift_3d/frames/f_012.ppm", w, h, rgb)
  } else if f == 13usize {
    return write_ppm("../10_phasedrift_3d/frames/f_013.ppm", w, h, rgb)
  } else if f == 14usize {
    return write_ppm("../10_phasedrift_3d/frames/f_014.ppm", w, h, rgb)
  } else if f == 15usize {
    return write_ppm("../10_phasedrift_3d/frames/f_015.ppm", w, h, rgb)
  } else if f == 16usize {
    return write_ppm("../10_phasedrift_3d/frames/f_016.ppm", w, h, rgb)
  } else if f == 17usize {
    return write_ppm("../10_phasedrift_3d/frames/f_017.ppm", w, h, rgb)
  } else if f == 18usize {
    return write_ppm("../10_phasedrift_3d/frames/f_018.ppm", w, h, rgb)
  } else if f == 19usize {
    return write_ppm("../10_phasedrift_3d/frames/f_019.ppm", w, h, rgb)
  } else if f == 20usize {
    return write_ppm("../10_phasedrift_3d/frames/f_020.ppm", w, h, rgb)
  } else if f == 21usize {
    return write_ppm("../10_phasedrift_3d/frames/f_021.ppm", w, h, rgb)
  } else if f == 22usize {
    return write_ppm("../10_phasedrift_3d/frames/f_022.ppm", w, h, rgb)
  } else if f == 23usize {
    return write_ppm("../10_phasedrift_3d/frames/f_023.ppm", w, h, rgb)
  } else if f == 24usize {
    return write_ppm("../10_phasedrift_3d/frames/f_024.ppm", w, h, rgb)
  } else if f == 25usize {
    return write_ppm("../10_phasedrift_3d/frames/f_025.ppm", w, h, rgb)
  } else if f == 26usize {
    return write_ppm("../10_phasedrift_3d/frames/f_026.ppm", w, h, rgb)
  } else if f == 27usize {
    return write_ppm("../10_phasedrift_3d/frames/f_027.ppm", w, h, rgb)
  } else if f == 28usize {
    return write_ppm("../10_phasedrift_3d/frames/f_028.ppm", w, h, rgb)
  } else if f == 29usize {
    return write_ppm("../10_phasedrift_3d/frames/f_029.ppm", w, h, rgb)
  } else if f == 30usize {
    return write_ppm("../10_phasedrift_3d/frames/f_030.ppm", w, h, rgb)
  } else if f == 31usize {
    return write_ppm("../10_phasedrift_3d/frames/f_031.ppm", w, h, rgb)
  } else if f == 32usize {
    return write_ppm("../10_phasedrift_3d/frames/f_032.ppm", w, h, rgb)
  } else if f == 33usize {
    return write_ppm("../10_phasedrift_3d/frames/f_033.ppm", w, h, rgb)
  } else if f == 34usize {
    return write_ppm("../10_phasedrift_3d/frames/f_034.ppm", w, h, rgb)
  } else if f == 35usize {
    return write_ppm("../10_phasedrift_3d/frames/f_035.ppm", w, h, rgb)
  } else if f == 36usize {
    return write_ppm("../10_phasedrift_3d/frames/f_036.ppm", w, h, rgb)
  } else if f == 37usize {
    return write_ppm("../10_phasedrift_3d/frames/f_037.ppm", w, h, rgb)
  } else if f == 38usize {
    return write_ppm("../10_phasedrift_3d/frames/f_038.ppm", w, h, rgb)
  } else if f == 39usize {
    return write_ppm("../10_phasedrift_3d/frames/f_039.ppm", w, h, rgb)
  } else if f == 40usize {
    return write_ppm("../10_phasedrift_3d/frames/f_040.ppm", w, h, rgb)
  } else if f == 41usize {
    return write_ppm("../10_phasedrift_3d/frames/f_041.ppm", w, h, rgb)
  } else if f == 42usize {
    return write_ppm("../10_phasedrift_3d/frames/f_042.ppm", w, h, rgb)
  } else if f == 43usize {
    return write_ppm("../10_phasedrift_3d/frames/f_043.ppm", w, h, rgb)
  } else if f == 44usize {
    return write_ppm("../10_phasedrift_3d/frames/f_044.ppm", w, h, rgb)
  } else if f == 45usize {
    return write_ppm("../10_phasedrift_3d/frames/f_045.ppm", w, h, rgb)
  } else if f == 46usize {
    return write_ppm("../10_phasedrift_3d/frames/f_046.ppm", w, h, rgb)
  } else if f == 47usize {
    return write_ppm("../10_phasedrift_3d/frames/f_047.ppm", w, h, rgb)
  } else if f == 48usize {
    return write_ppm("../10_phasedrift_3d/frames/f_048.ppm", w, h, rgb)
  } else if f == 49usize {
    return write_ppm("../10_phasedrift_3d/frames/f_049.ppm", w, h, rgb)
  } else if f == 50usize {
    return write_ppm("../10_phasedrift_3d/frames/f_050.ppm", w, h, rgb)
  } else if f == 51usize {
    return write_ppm("../10_phasedrift_3d/frames/f_051.ppm", w, h, rgb)
  } else if f == 52usize {
    return write_ppm("../10_phasedrift_3d/frames/f_052.ppm", w, h, rgb)
  } else if f == 53usize {
    return write_ppm("../10_phasedrift_3d/frames/f_053.ppm", w, h, rgb)
  } else if f == 54usize {
    return write_ppm("../10_phasedrift_3d/frames/f_054.ppm", w, h, rgb)
  } else if f == 55usize {
    return write_ppm("../10_phasedrift_3d/frames/f_055.ppm", w, h, rgb)
  } else if f == 56usize {
    return write_ppm("../10_phasedrift_3d/frames/f_056.ppm", w, h, rgb)
  } else if f == 57usize {
    return write_ppm("../10_phasedrift_3d/frames/f_057.ppm", w, h, rgb)
  } else if f == 58usize {
    return write_ppm("../10_phasedrift_3d/frames/f_058.ppm", w, h, rgb)
  } else if f == 59usize {
    return write_ppm("../10_phasedrift_3d/frames/f_059.ppm", w, h, rgb)
  } else if f == 60usize {
    return write_ppm("../10_phasedrift_3d/frames/f_060.ppm", w, h, rgb)
  } else if f == 61usize {
    return write_ppm("../10_phasedrift_3d/frames/f_061.ppm", w, h, rgb)
  } else if f == 62usize {
    return write_ppm("../10_phasedrift_3d/frames/f_062.ppm", w, h, rgb)
  } else if f == 63usize {
    return write_ppm("../10_phasedrift_3d/frames/f_063.ppm", w, h, rgb)
  } else if f == 64usize {
    return write_ppm("../10_phasedrift_3d/frames/f_064.ppm", w, h, rgb)
  } else if f == 65usize {
    return write_ppm("../10_phasedrift_3d/frames/f_065.ppm", w, h, rgb)
  } else if f == 66usize {
    return write_ppm("../10_phasedrift_3d/frames/f_066.ppm", w, h, rgb)
  } else if f == 67usize {
    return write_ppm("../10_phasedrift_3d/frames/f_067.ppm", w, h, rgb)
  } else if f == 68usize {
    return write_ppm("../10_phasedrift_3d/frames/f_068.ppm", w, h, rgb)
  } else if f == 69usize {
    return write_ppm("../10_phasedrift_3d/frames/f_069.ppm", w, h, rgb)
  } else if f == 70usize {
    return write_ppm("../10_phasedrift_3d/frames/f_070.ppm", w, h, rgb)
  } else if f == 71usize {
    return write_ppm("../10_phasedrift_3d/frames/f_071.ppm", w, h, rgb)
  } else if f == 72usize {
    return write_ppm("../10_phasedrift_3d/frames/f_072.ppm", w, h, rgb)
  } else if f == 73usize {
    return write_ppm("../10_phasedrift_3d/frames/f_073.ppm", w, h, rgb)
  } else if f == 74usize {
    return write_ppm("../10_phasedrift_3d/frames/f_074.ppm", w, h, rgb)
  } else if f == 75usize {
    return write_ppm("../10_phasedrift_3d/frames/f_075.ppm", w, h, rgb)
  } else if f == 76usize {
    return write_ppm("../10_phasedrift_3d/frames/f_076.ppm", w, h, rgb)
  } else if f == 77usize {
    return write_ppm("../10_phasedrift_3d/frames/f_077.ppm", w, h, rgb)
  } else if f == 78usize {
    return write_ppm("../10_phasedrift_3d/frames/f_078.ppm", w, h, rgb)
  } else if f == 79usize {
    return write_ppm("../10_phasedrift_3d/frames/f_079.ppm", w, h, rgb)
  } else if f == 80usize {
    return write_ppm("../10_phasedrift_3d/frames/f_080.ppm", w, h, rgb)
  } else if f == 81usize {
    return write_ppm("../10_phasedrift_3d/frames/f_081.ppm", w, h, rgb)
  } else if f == 82usize {
    return write_ppm("../10_phasedrift_3d/frames/f_082.ppm", w, h, rgb)
  } else if f == 83usize {
    return write_ppm("../10_phasedrift_3d/frames/f_083.ppm", w, h, rgb)
  } else if f == 84usize {
    return write_ppm("../10_phasedrift_3d/frames/f_084.ppm", w, h, rgb)
  } else if f == 85usize {
    return write_ppm("../10_phasedrift_3d/frames/f_085.ppm", w, h, rgb)
  } else if f == 86usize {
    return write_ppm("../10_phasedrift_3d/frames/f_086.ppm", w, h, rgb)
  } else if f == 87usize {
    return write_ppm("../10_phasedrift_3d/frames/f_087.ppm", w, h, rgb)
  } else if f == 88usize {
    return write_ppm("../10_phasedrift_3d/frames/f_088.ppm", w, h, rgb)
  } else if f == 89usize {
    return write_ppm("../10_phasedrift_3d/frames/f_089.ppm", w, h, rgb)
  } else if f == 90usize {
    return write_ppm("../10_phasedrift_3d/frames/f_090.ppm", w, h, rgb)
  } else if f == 91usize {
    return write_ppm("../10_phasedrift_3d/frames/f_091.ppm", w, h, rgb)
  } else if f == 92usize {
    return write_ppm("../10_phasedrift_3d/frames/f_092.ppm", w, h, rgb)
  } else if f == 93usize {
    return write_ppm("../10_phasedrift_3d/frames/f_093.ppm", w, h, rgb)
  } else if f == 94usize {
    return write_ppm("../10_phasedrift_3d/frames/f_094.ppm", w, h, rgb)
  } else if f == 95usize {
    return write_ppm("../10_phasedrift_3d/frames/f_095.ppm", w, h, rgb)
  } else if f == 96usize {
    return write_ppm("../10_phasedrift_3d/frames/f_096.ppm", w, h, rgb)
  } else if f == 97usize {
    return write_ppm("../10_phasedrift_3d/frames/f_097.ppm", w, h, rgb)
  } else if f == 98usize {
    return write_ppm("../10_phasedrift_3d/frames/f_098.ppm", w, h, rgb)
  } else if f == 99usize {
    return write_ppm("../10_phasedrift_3d/frames/f_099.ppm", w, h, rgb)
  } else if f == 100usize {
    return write_ppm("../10_phasedrift_3d/frames/f_100.ppm", w, h, rgb)
  } else if f == 101usize {
    return write_ppm("../10_phasedrift_3d/frames/f_101.ppm", w, h, rgb)
  } else if f == 102usize {
    return write_ppm("../10_phasedrift_3d/frames/f_102.ppm", w, h, rgb)
  } else if f == 103usize {
    return write_ppm("../10_phasedrift_3d/frames/f_103.ppm", w, h, rgb)
  } else if f == 104usize {
    return write_ppm("../10_phasedrift_3d/frames/f_104.ppm", w, h, rgb)
  } else if f == 105usize {
    return write_ppm("../10_phasedrift_3d/frames/f_105.ppm", w, h, rgb)
  } else if f == 106usize {
    return write_ppm("../10_phasedrift_3d/frames/f_106.ppm", w, h, rgb)
  } else if f == 107usize {
    return write_ppm("../10_phasedrift_3d/frames/f_107.ppm", w, h, rgb)
  } else if f == 108usize {
    return write_ppm("../10_phasedrift_3d/frames/f_108.ppm", w, h, rgb)
  } else if f == 109usize {
    return write_ppm("../10_phasedrift_3d/frames/f_109.ppm", w, h, rgb)
  } else if f == 110usize {
    return write_ppm("../10_phasedrift_3d/frames/f_110.ppm", w, h, rgb)
  } else if f == 111usize {
    return write_ppm("../10_phasedrift_3d/frames/f_111.ppm", w, h, rgb)
  } else if f == 112usize {
    return write_ppm("../10_phasedrift_3d/frames/f_112.ppm", w, h, rgb)
  } else if f == 113usize {
    return write_ppm("../10_phasedrift_3d/frames/f_113.ppm", w, h, rgb)
  } else if f == 114usize {
    return write_ppm("../10_phasedrift_3d/frames/f_114.ppm", w, h, rgb)
  } else if f == 115usize {
    return write_ppm("../10_phasedrift_3d/frames/f_115.ppm", w, h, rgb)
  } else if f == 116usize {
    return write_ppm("../10_phasedrift_3d/frames/f_116.ppm", w, h, rgb)
  } else if f == 117usize {
    return write_ppm("../10_phasedrift_3d/frames/f_117.ppm", w, h, rgb)
  } else if f == 118usize {
    return write_ppm("../10_phasedrift_3d/frames/f_118.ppm", w, h, rgb)
  } else if f == 119usize {
    return write_ppm("../10_phasedrift_3d/frames/f_119.ppm", w, h, rgb)
  } else if f == 120usize {
    return write_ppm("../10_phasedrift_3d/frames/f_120.ppm", w, h, rgb)
  } else if f == 121usize {
    return write_ppm("../10_phasedrift_3d/frames/f_121.ppm", w, h, rgb)
  } else if f == 122usize {
    return write_ppm("../10_phasedrift_3d/frames/f_122.ppm", w, h, rgb)
  } else if f == 123usize {
    return write_ppm("../10_phasedrift_3d/frames/f_123.ppm", w, h, rgb)
  } else if f == 124usize {
    return write_ppm("../10_phasedrift_3d/frames/f_124.ppm", w, h, rgb)
  } else if f == 125usize {
    return write_ppm("../10_phasedrift_3d/frames/f_125.ppm", w, h, rgb)
  } else if f == 126usize {
    return write_ppm("../10_phasedrift_3d/frames/f_126.ppm", w, h, rgb)
  } else if f == 127usize {
    return write_ppm("../10_phasedrift_3d/frames/f_127.ppm", w, h, rgb)
  } else if f == 128usize {
    return write_ppm("../10_phasedrift_3d/frames/f_128.ppm", w, h, rgb)
  } else if f == 129usize {
    return write_ppm("../10_phasedrift_3d/frames/f_129.ppm", w, h, rgb)
  } else if f == 130usize {
    return write_ppm("../10_phasedrift_3d/frames/f_130.ppm", w, h, rgb)
  } else if f == 131usize {
    return write_ppm("../10_phasedrift_3d/frames/f_131.ppm", w, h, rgb)
  } else if f == 132usize {
    return write_ppm("../10_phasedrift_3d/frames/f_132.ppm", w, h, rgb)
  } else if f == 133usize {
    return write_ppm("../10_phasedrift_3d/frames/f_133.ppm", w, h, rgb)
  } else if f == 134usize {
    return write_ppm("../10_phasedrift_3d/frames/f_134.ppm", w, h, rgb)
  } else if f == 135usize {
    return write_ppm("../10_phasedrift_3d/frames/f_135.ppm", w, h, rgb)
  } else if f == 136usize {
    return write_ppm("../10_phasedrift_3d/frames/f_136.ppm", w, h, rgb)
  } else if f == 137usize {
    return write_ppm("../10_phasedrift_3d/frames/f_137.ppm", w, h, rgb)
  } else if f == 138usize {
    return write_ppm("../10_phasedrift_3d/frames/f_138.ppm", w, h, rgb)
  } else if f == 139usize {
    return write_ppm("../10_phasedrift_3d/frames/f_139.ppm", w, h, rgb)
  } else if f == 140usize {
    return write_ppm("../10_phasedrift_3d/frames/f_140.ppm", w, h, rgb)
  } else if f == 141usize {
    return write_ppm("../10_phasedrift_3d/frames/f_141.ppm", w, h, rgb)
  } else if f == 142usize {
    return write_ppm("../10_phasedrift_3d/frames/f_142.ppm", w, h, rgb)
  } else if f == 143usize {
    return write_ppm("../10_phasedrift_3d/frames/f_143.ppm", w, h, rgb)
  } else if f == 144usize {
    return write_ppm("../10_phasedrift_3d/frames/f_144.ppm", w, h, rgb)
  } else if f == 145usize {
    return write_ppm("../10_phasedrift_3d/frames/f_145.ppm", w, h, rgb)
  } else if f == 146usize {
    return write_ppm("../10_phasedrift_3d/frames/f_146.ppm", w, h, rgb)
  } else if f == 147usize {
    return write_ppm("../10_phasedrift_3d/frames/f_147.ppm", w, h, rgb)
  } else if f == 148usize {
    return write_ppm("../10_phasedrift_3d/frames/f_148.ppm", w, h, rgb)
  } else if f == 149usize {
    return write_ppm("../10_phasedrift_3d/frames/f_149.ppm", w, h, rgb)
  } else if f == 150usize {
    return write_ppm("../10_phasedrift_3d/frames/f_150.ppm", w, h, rgb)
  } else if f == 151usize {
    return write_ppm("../10_phasedrift_3d/frames/f_151.ppm", w, h, rgb)
  } else if f == 152usize {
    return write_ppm("../10_phasedrift_3d/frames/f_152.ppm", w, h, rgb)
  } else if f == 153usize {
    return write_ppm("../10_phasedrift_3d/frames/f_153.ppm", w, h, rgb)
  } else if f == 154usize {
    return write_ppm("../10_phasedrift_3d/frames/f_154.ppm", w, h, rgb)
  } else if f == 155usize {
    return write_ppm("../10_phasedrift_3d/frames/f_155.ppm", w, h, rgb)
  } else if f == 156usize {
    return write_ppm("../10_phasedrift_3d/frames/f_156.ppm", w, h, rgb)
  } else if f == 157usize {
    return write_ppm("../10_phasedrift_3d/frames/f_157.ppm", w, h, rgb)
  } else if f == 158usize {
    return write_ppm("../10_phasedrift_3d/frames/f_158.ppm", w, h, rgb)
  } else if f == 159usize {
    return write_ppm("../10_phasedrift_3d/frames/f_159.ppm", w, h, rgb)
  } else if f == 160usize {
    return write_ppm("../10_phasedrift_3d/frames/f_160.ppm", w, h, rgb)
  } else if f == 161usize {
    return write_ppm("../10_phasedrift_3d/frames/f_161.ppm", w, h, rgb)
  } else if f == 162usize {
    return write_ppm("../10_phasedrift_3d/frames/f_162.ppm", w, h, rgb)
  } else if f == 163usize {
    return write_ppm("../10_phasedrift_3d/frames/f_163.ppm", w, h, rgb)
  } else if f == 164usize {
    return write_ppm("../10_phasedrift_3d/frames/f_164.ppm", w, h, rgb)
  } else if f == 165usize {
    return write_ppm("../10_phasedrift_3d/frames/f_165.ppm", w, h, rgb)
  } else if f == 166usize {
    return write_ppm("../10_phasedrift_3d/frames/f_166.ppm", w, h, rgb)
  } else if f == 167usize {
    return write_ppm("../10_phasedrift_3d/frames/f_167.ppm", w, h, rgb)
  } else if f == 168usize {
    return write_ppm("../10_phasedrift_3d/frames/f_168.ppm", w, h, rgb)
  } else if f == 169usize {
    return write_ppm("../10_phasedrift_3d/frames/f_169.ppm", w, h, rgb)
  } else if f == 170usize {
    return write_ppm("../10_phasedrift_3d/frames/f_170.ppm", w, h, rgb)
  } else if f == 171usize {
    return write_ppm("../10_phasedrift_3d/frames/f_171.ppm", w, h, rgb)
  } else if f == 172usize {
    return write_ppm("../10_phasedrift_3d/frames/f_172.ppm", w, h, rgb)
  } else if f == 173usize {
    return write_ppm("../10_phasedrift_3d/frames/f_173.ppm", w, h, rgb)
  } else if f == 174usize {
    return write_ppm("../10_phasedrift_3d/frames/f_174.ppm", w, h, rgb)
  } else if f == 175usize {
    return write_ppm("../10_phasedrift_3d/frames/f_175.ppm", w, h, rgb)
  } else if f == 176usize {
    return write_ppm("../10_phasedrift_3d/frames/f_176.ppm", w, h, rgb)
  } else if f == 177usize {
    return write_ppm("../10_phasedrift_3d/frames/f_177.ppm", w, h, rgb)
  } else if f == 178usize {
    return write_ppm("../10_phasedrift_3d/frames/f_178.ppm", w, h, rgb)
  } else if f == 179usize {
    return write_ppm("../10_phasedrift_3d/frames/f_179.ppm", w, h, rgb)
  } else if f == 180usize {
    return write_ppm("../10_phasedrift_3d/frames/f_180.ppm", w, h, rgb)
  } else if f == 181usize {
    return write_ppm("../10_phasedrift_3d/frames/f_181.ppm", w, h, rgb)
  } else if f == 182usize {
    return write_ppm("../10_phasedrift_3d/frames/f_182.ppm", w, h, rgb)
  } else if f == 183usize {
    return write_ppm("../10_phasedrift_3d/frames/f_183.ppm", w, h, rgb)
  } else if f == 184usize {
    return write_ppm("../10_phasedrift_3d/frames/f_184.ppm", w, h, rgb)
  } else if f == 185usize {
    return write_ppm("../10_phasedrift_3d/frames/f_185.ppm", w, h, rgb)
  } else if f == 186usize {
    return write_ppm("../10_phasedrift_3d/frames/f_186.ppm", w, h, rgb)
  } else if f == 187usize {
    return write_ppm("../10_phasedrift_3d/frames/f_187.ppm", w, h, rgb)
  } else if f == 188usize {
    return write_ppm("../10_phasedrift_3d/frames/f_188.ppm", w, h, rgb)
  } else if f == 189usize {
    return write_ppm("../10_phasedrift_3d/frames/f_189.ppm", w, h, rgb)
  } else if f == 190usize {
    return write_ppm("../10_phasedrift_3d/frames/f_190.ppm", w, h, rgb)
  } else if f == 191usize {
    return write_ppm("../10_phasedrift_3d/frames/f_191.ppm", w, h, rgb)
  } else if f == 192usize {
    return write_ppm("../10_phasedrift_3d/frames/f_192.ppm", w, h, rgb)
  } else if f == 193usize {
    return write_ppm("../10_phasedrift_3d/frames/f_193.ppm", w, h, rgb)
  } else if f == 194usize {
    return write_ppm("../10_phasedrift_3d/frames/f_194.ppm", w, h, rgb)
  } else if f == 195usize {
    return write_ppm("../10_phasedrift_3d/frames/f_195.ppm", w, h, rgb)
  } else if f == 196usize {
    return write_ppm("../10_phasedrift_3d/frames/f_196.ppm", w, h, rgb)
  } else if f == 197usize {
    return write_ppm("../10_phasedrift_3d/frames/f_197.ppm", w, h, rgb)
  } else if f == 198usize {
    return write_ppm("../10_phasedrift_3d/frames/f_198.ppm", w, h, rgb)
  } else if f == 199usize {
    return write_ppm("../10_phasedrift_3d/frames/f_199.ppm", w, h, rgb)
  } else if f == 200usize {
    return write_ppm("../10_phasedrift_3d/frames/f_200.ppm", w, h, rgb)
  } else if f == 201usize {
    return write_ppm("../10_phasedrift_3d/frames/f_201.ppm", w, h, rgb)
  } else if f == 202usize {
    return write_ppm("../10_phasedrift_3d/frames/f_202.ppm", w, h, rgb)
  } else if f == 203usize {
    return write_ppm("../10_phasedrift_3d/frames/f_203.ppm", w, h, rgb)
  } else if f == 204usize {
    return write_ppm("../10_phasedrift_3d/frames/f_204.ppm", w, h, rgb)
  } else if f == 205usize {
    return write_ppm("../10_phasedrift_3d/frames/f_205.ppm", w, h, rgb)
  } else if f == 206usize {
    return write_ppm("../10_phasedrift_3d/frames/f_206.ppm", w, h, rgb)
  } else if f == 207usize {
    return write_ppm("../10_phasedrift_3d/frames/f_207.ppm", w, h, rgb)
  } else if f == 208usize {
    return write_ppm("../10_phasedrift_3d/frames/f_208.ppm", w, h, rgb)
  } else if f == 209usize {
    return write_ppm("../10_phasedrift_3d/frames/f_209.ppm", w, h, rgb)
  } else if f == 210usize {
    return write_ppm("../10_phasedrift_3d/frames/f_210.ppm", w, h, rgb)
  } else if f == 211usize {
    return write_ppm("../10_phasedrift_3d/frames/f_211.ppm", w, h, rgb)
  } else if f == 212usize {
    return write_ppm("../10_phasedrift_3d/frames/f_212.ppm", w, h, rgb)
  } else if f == 213usize {
    return write_ppm("../10_phasedrift_3d/frames/f_213.ppm", w, h, rgb)
  } else if f == 214usize {
    return write_ppm("../10_phasedrift_3d/frames/f_214.ppm", w, h, rgb)
  } else if f == 215usize {
    return write_ppm("../10_phasedrift_3d/frames/f_215.ppm", w, h, rgb)
  } else if f == 216usize {
    return write_ppm("../10_phasedrift_3d/frames/f_216.ppm", w, h, rgb)
  } else if f == 217usize {
    return write_ppm("../10_phasedrift_3d/frames/f_217.ppm", w, h, rgb)
  } else if f == 218usize {
    return write_ppm("../10_phasedrift_3d/frames/f_218.ppm", w, h, rgb)
  } else if f == 219usize {
    return write_ppm("../10_phasedrift_3d/frames/f_219.ppm", w, h, rgb)
  } else if f == 220usize {
    return write_ppm("../10_phasedrift_3d/frames/f_220.ppm", w, h, rgb)
  } else if f == 221usize {
    return write_ppm("../10_phasedrift_3d/frames/f_221.ppm", w, h, rgb)
  } else if f == 222usize {
    return write_ppm("../10_phasedrift_3d/frames/f_222.ppm", w, h, rgb)
  } else if f == 223usize {
    return write_ppm("../10_phasedrift_3d/frames/f_223.ppm", w, h, rgb)
  } else if f == 224usize {
    return write_ppm("../10_phasedrift_3d/frames/f_224.ppm", w, h, rgb)
  } else if f == 225usize {
    return write_ppm("../10_phasedrift_3d/frames/f_225.ppm", w, h, rgb)
  } else if f == 226usize {
    return write_ppm("../10_phasedrift_3d/frames/f_226.ppm", w, h, rgb)
  } else if f == 227usize {
    return write_ppm("../10_phasedrift_3d/frames/f_227.ppm", w, h, rgb)
  } else if f == 228usize {
    return write_ppm("../10_phasedrift_3d/frames/f_228.ppm", w, h, rgb)
  } else if f == 229usize {
    return write_ppm("../10_phasedrift_3d/frames/f_229.ppm", w, h, rgb)
  } else if f == 230usize {
    return write_ppm("../10_phasedrift_3d/frames/f_230.ppm", w, h, rgb)
  } else if f == 231usize {
    return write_ppm("../10_phasedrift_3d/frames/f_231.ppm", w, h, rgb)
  } else if f == 232usize {
    return write_ppm("../10_phasedrift_3d/frames/f_232.ppm", w, h, rgb)
  } else if f == 233usize {
    return write_ppm("../10_phasedrift_3d/frames/f_233.ppm", w, h, rgb)
  } else if f == 234usize {
    return write_ppm("../10_phasedrift_3d/frames/f_234.ppm", w, h, rgb)
  } else if f == 235usize {
    return write_ppm("../10_phasedrift_3d/frames/f_235.ppm", w, h, rgb)
  } else if f == 236usize {
    return write_ppm("../10_phasedrift_3d/frames/f_236.ppm", w, h, rgb)
  } else if f == 237usize {
    return write_ppm("../10_phasedrift_3d/frames/f_237.ppm", w, h, rgb)
  } else if f == 238usize {
    return write_ppm("../10_phasedrift_3d/frames/f_238.ppm", w, h, rgb)
  } else if f == 239usize {
    return write_ppm("../10_phasedrift_3d/frames/f_239.ppm", w, h, rgb)
  } else if f == 240usize {
    return write_ppm("../10_phasedrift_3d/frames/f_240.ppm", w, h, rgb)
  } else if f == 241usize {
    return write_ppm("../10_phasedrift_3d/frames/f_241.ppm", w, h, rgb)
  } else if f == 242usize {
    return write_ppm("../10_phasedrift_3d/frames/f_242.ppm", w, h, rgb)
  } else if f == 243usize {
    return write_ppm("../10_phasedrift_3d/frames/f_243.ppm", w, h, rgb)
  } else if f == 244usize {
    return write_ppm("../10_phasedrift_3d/frames/f_244.ppm", w, h, rgb)
  } else if f == 245usize {
    return write_ppm("../10_phasedrift_3d/frames/f_245.ppm", w, h, rgb)
  } else if f == 246usize {
    return write_ppm("../10_phasedrift_3d/frames/f_246.ppm", w, h, rgb)
  } else if f == 247usize {
    return write_ppm("../10_phasedrift_3d/frames/f_247.ppm", w, h, rgb)
  } else if f == 248usize {
    return write_ppm("../10_phasedrift_3d/frames/f_248.ppm", w, h, rgb)
  } else if f == 249usize {
    return write_ppm("../10_phasedrift_3d/frames/f_249.ppm", w, h, rgb)
  } else if f == 250usize {
    return write_ppm("../10_phasedrift_3d/frames/f_250.ppm", w, h, rgb)
  } else if f == 251usize {
    return write_ppm("../10_phasedrift_3d/frames/f_251.ppm", w, h, rgb)
  } else if f == 252usize {
    return write_ppm("../10_phasedrift_3d/frames/f_252.ppm", w, h, rgb)
  } else if f == 253usize {
    return write_ppm("../10_phasedrift_3d/frames/f_253.ppm", w, h, rgb)
  } else if f == 254usize {
    return write_ppm("../10_phasedrift_3d/frames/f_254.ppm", w, h, rgb)
  } else if f == 255usize {
    return write_ppm("../10_phasedrift_3d/frames/f_255.ppm", w, h, rgb)
  } else if f == 256usize {
    return write_ppm("../10_phasedrift_3d/frames/f_256.ppm", w, h, rgb)
  } else if f == 257usize {
    return write_ppm("../10_phasedrift_3d/frames/f_257.ppm", w, h, rgb)
  } else if f == 258usize {
    return write_ppm("../10_phasedrift_3d/frames/f_258.ppm", w, h, rgb)
  } else if f == 259usize {
    return write_ppm("../10_phasedrift_3d/frames/f_259.ppm", w, h, rgb)
  } else if f == 260usize {
    return write_ppm("../10_phasedrift_3d/frames/f_260.ppm", w, h, rgb)
  } else if f == 261usize {
    return write_ppm("../10_phasedrift_3d/frames/f_261.ppm", w, h, rgb)
  } else if f == 262usize {
    return write_ppm("../10_phasedrift_3d/frames/f_262.ppm", w, h, rgb)
  } else if f == 263usize {
    return write_ppm("../10_phasedrift_3d/frames/f_263.ppm", w, h, rgb)
  } else if f == 264usize {
    return write_ppm("../10_phasedrift_3d/frames/f_264.ppm", w, h, rgb)
  } else if f == 265usize {
    return write_ppm("../10_phasedrift_3d/frames/f_265.ppm", w, h, rgb)
  } else if f == 266usize {
    return write_ppm("../10_phasedrift_3d/frames/f_266.ppm", w, h, rgb)
  } else if f == 267usize {
    return write_ppm("../10_phasedrift_3d/frames/f_267.ppm", w, h, rgb)
  } else if f == 268usize {
    return write_ppm("../10_phasedrift_3d/frames/f_268.ppm", w, h, rgb)
  } else if f == 269usize {
    return write_ppm("../10_phasedrift_3d/frames/f_269.ppm", w, h, rgb)
  } else if f == 270usize {
    return write_ppm("../10_phasedrift_3d/frames/f_270.ppm", w, h, rgb)
  } else if f == 271usize {
    return write_ppm("../10_phasedrift_3d/frames/f_271.ppm", w, h, rgb)
  } else if f == 272usize {
    return write_ppm("../10_phasedrift_3d/frames/f_272.ppm", w, h, rgb)
  } else if f == 273usize {
    return write_ppm("../10_phasedrift_3d/frames/f_273.ppm", w, h, rgb)
  } else if f == 274usize {
    return write_ppm("../10_phasedrift_3d/frames/f_274.ppm", w, h, rgb)
  } else if f == 275usize {
    return write_ppm("../10_phasedrift_3d/frames/f_275.ppm", w, h, rgb)
  } else if f == 276usize {
    return write_ppm("../10_phasedrift_3d/frames/f_276.ppm", w, h, rgb)
  } else if f == 277usize {
    return write_ppm("../10_phasedrift_3d/frames/f_277.ppm", w, h, rgb)
  } else if f == 278usize {
    return write_ppm("../10_phasedrift_3d/frames/f_278.ppm", w, h, rgb)
  } else if f == 279usize {
    return write_ppm("../10_phasedrift_3d/frames/f_279.ppm", w, h, rgb)
  } else if f == 280usize {
    return write_ppm("../10_phasedrift_3d/frames/f_280.ppm", w, h, rgb)
  } else if f == 281usize {
    return write_ppm("../10_phasedrift_3d/frames/f_281.ppm", w, h, rgb)
  } else if f == 282usize {
    return write_ppm("../10_phasedrift_3d/frames/f_282.ppm", w, h, rgb)
  } else if f == 283usize {
    return write_ppm("../10_phasedrift_3d/frames/f_283.ppm", w, h, rgb)
  } else if f == 284usize {
    return write_ppm("../10_phasedrift_3d/frames/f_284.ppm", w, h, rgb)
  } else if f == 285usize {
    return write_ppm("../10_phasedrift_3d/frames/f_285.ppm", w, h, rgb)
  } else if f == 286usize {
    return write_ppm("../10_phasedrift_3d/frames/f_286.ppm", w, h, rgb)
  } else if f == 287usize {
    return write_ppm("../10_phasedrift_3d/frames/f_287.ppm", w, h, rgb)
  } else if f == 288usize {
    return write_ppm("../10_phasedrift_3d/frames/f_288.ppm", w, h, rgb)
  } else if f == 289usize {
    return write_ppm("../10_phasedrift_3d/frames/f_289.ppm", w, h, rgb)
  } else if f == 290usize {
    return write_ppm("../10_phasedrift_3d/frames/f_290.ppm", w, h, rgb)
  } else if f == 291usize {
    return write_ppm("../10_phasedrift_3d/frames/f_291.ppm", w, h, rgb)
  } else if f == 292usize {
    return write_ppm("../10_phasedrift_3d/frames/f_292.ppm", w, h, rgb)
  } else if f == 293usize {
    return write_ppm("../10_phasedrift_3d/frames/f_293.ppm", w, h, rgb)
  } else if f == 294usize {
    return write_ppm("../10_phasedrift_3d/frames/f_294.ppm", w, h, rgb)
  } else if f == 295usize {
    return write_ppm("../10_phasedrift_3d/frames/f_295.ppm", w, h, rgb)
  } else if f == 296usize {
    return write_ppm("../10_phasedrift_3d/frames/f_296.ppm", w, h, rgb)
  } else if f == 297usize {
    return write_ppm("../10_phasedrift_3d/frames/f_297.ppm", w, h, rgb)
  } else if f == 298usize {
    return write_ppm("../10_phasedrift_3d/frames/f_298.ppm", w, h, rgb)
  } else if f == 299usize {
    return write_ppm("../10_phasedrift_3d/frames/f_299.ppm", w, h, rgb)
  } else if f == 300usize {
    return write_ppm("../10_phasedrift_3d/frames/f_300.ppm", w, h, rgb)
  } else if f == 301usize {
    return write_ppm("../10_phasedrift_3d/frames/f_301.ppm", w, h, rgb)
  } else if f == 302usize {
    return write_ppm("../10_phasedrift_3d/frames/f_302.ppm", w, h, rgb)
  } else if f == 303usize {
    return write_ppm("../10_phasedrift_3d/frames/f_303.ppm", w, h, rgb)
  } else if f == 304usize {
    return write_ppm("../10_phasedrift_3d/frames/f_304.ppm", w, h, rgb)
  } else if f == 305usize {
    return write_ppm("../10_phasedrift_3d/frames/f_305.ppm", w, h, rgb)
  } else if f == 306usize {
    return write_ppm("../10_phasedrift_3d/frames/f_306.ppm", w, h, rgb)
  } else if f == 307usize {
    return write_ppm("../10_phasedrift_3d/frames/f_307.ppm", w, h, rgb)
  } else if f == 308usize {
    return write_ppm("../10_phasedrift_3d/frames/f_308.ppm", w, h, rgb)
  } else if f == 309usize {
    return write_ppm("../10_phasedrift_3d/frames/f_309.ppm", w, h, rgb)
  } else if f == 310usize {
    return write_ppm("../10_phasedrift_3d/frames/f_310.ppm", w, h, rgb)
  } else if f == 311usize {
    return write_ppm("../10_phasedrift_3d/frames/f_311.ppm", w, h, rgb)
  } else if f == 312usize {
    return write_ppm("../10_phasedrift_3d/frames/f_312.ppm", w, h, rgb)
  } else if f == 313usize {
    return write_ppm("../10_phasedrift_3d/frames/f_313.ppm", w, h, rgb)
  } else if f == 314usize {
    return write_ppm("../10_phasedrift_3d/frames/f_314.ppm", w, h, rgb)
  } else if f == 315usize {
    return write_ppm("../10_phasedrift_3d/frames/f_315.ppm", w, h, rgb)
  } else if f == 316usize {
    return write_ppm("../10_phasedrift_3d/frames/f_316.ppm", w, h, rgb)
  } else if f == 317usize {
    return write_ppm("../10_phasedrift_3d/frames/f_317.ppm", w, h, rgb)
  } else if f == 318usize {
    return write_ppm("../10_phasedrift_3d/frames/f_318.ppm", w, h, rgb)
  } else if f == 319usize {
    return write_ppm("../10_phasedrift_3d/frames/f_319.ppm", w, h, rgb)
  } else if f == 320usize {
    return write_ppm("../10_phasedrift_3d/frames/f_320.ppm", w, h, rgb)
  } else if f == 321usize {
    return write_ppm("../10_phasedrift_3d/frames/f_321.ppm", w, h, rgb)
  } else if f == 322usize {
    return write_ppm("../10_phasedrift_3d/frames/f_322.ppm", w, h, rgb)
  } else if f == 323usize {
    return write_ppm("../10_phasedrift_3d/frames/f_323.ppm", w, h, rgb)
  } else if f == 324usize {
    return write_ppm("../10_phasedrift_3d/frames/f_324.ppm", w, h, rgb)
  } else if f == 325usize {
    return write_ppm("../10_phasedrift_3d/frames/f_325.ppm", w, h, rgb)
  } else if f == 326usize {
    return write_ppm("../10_phasedrift_3d/frames/f_326.ppm", w, h, rgb)
  } else if f == 327usize {
    return write_ppm("../10_phasedrift_3d/frames/f_327.ppm", w, h, rgb)
  } else if f == 328usize {
    return write_ppm("../10_phasedrift_3d/frames/f_328.ppm", w, h, rgb)
  } else if f == 329usize {
    return write_ppm("../10_phasedrift_3d/frames/f_329.ppm", w, h, rgb)
  } else if f == 330usize {
    return write_ppm("../10_phasedrift_3d/frames/f_330.ppm", w, h, rgb)
  } else if f == 331usize {
    return write_ppm("../10_phasedrift_3d/frames/f_331.ppm", w, h, rgb)
  } else if f == 332usize {
    return write_ppm("../10_phasedrift_3d/frames/f_332.ppm", w, h, rgb)
  } else if f == 333usize {
    return write_ppm("../10_phasedrift_3d/frames/f_333.ppm", w, h, rgb)
  } else if f == 334usize {
    return write_ppm("../10_phasedrift_3d/frames/f_334.ppm", w, h, rgb)
  } else if f == 335usize {
    return write_ppm("../10_phasedrift_3d/frames/f_335.ppm", w, h, rgb)
  } else if f == 336usize {
    return write_ppm("../10_phasedrift_3d/frames/f_336.ppm", w, h, rgb)
  } else if f == 337usize {
    return write_ppm("../10_phasedrift_3d/frames/f_337.ppm", w, h, rgb)
  } else if f == 338usize {
    return write_ppm("../10_phasedrift_3d/frames/f_338.ppm", w, h, rgb)
  } else if f == 339usize {
    return write_ppm("../10_phasedrift_3d/frames/f_339.ppm", w, h, rgb)
  } else if f == 340usize {
    return write_ppm("../10_phasedrift_3d/frames/f_340.ppm", w, h, rgb)
  } else if f == 341usize {
    return write_ppm("../10_phasedrift_3d/frames/f_341.ppm", w, h, rgb)
  } else if f == 342usize {
    return write_ppm("../10_phasedrift_3d/frames/f_342.ppm", w, h, rgb)
  } else if f == 343usize {
    return write_ppm("../10_phasedrift_3d/frames/f_343.ppm", w, h, rgb)
  } else if f == 344usize {
    return write_ppm("../10_phasedrift_3d/frames/f_344.ppm", w, h, rgb)
  } else if f == 345usize {
    return write_ppm("../10_phasedrift_3d/frames/f_345.ppm", w, h, rgb)
  } else if f == 346usize {
    return write_ppm("../10_phasedrift_3d/frames/f_346.ppm", w, h, rgb)
  } else if f == 347usize {
    return write_ppm("../10_phasedrift_3d/frames/f_347.ppm", w, h, rgb)
  } else if f == 348usize {
    return write_ppm("../10_phasedrift_3d/frames/f_348.ppm", w, h, rgb)
  } else if f == 349usize {
    return write_ppm("../10_phasedrift_3d/frames/f_349.ppm", w, h, rgb)
  } else if f == 350usize {
    return write_ppm("../10_phasedrift_3d/frames/f_350.ppm", w, h, rgb)
  } else if f == 351usize {
    return write_ppm("../10_phasedrift_3d/frames/f_351.ppm", w, h, rgb)
  } else if f == 352usize {
    return write_ppm("../10_phasedrift_3d/frames/f_352.ppm", w, h, rgb)
  } else if f == 353usize {
    return write_ppm("../10_phasedrift_3d/frames/f_353.ppm", w, h, rgb)
  } else if f == 354usize {
    return write_ppm("../10_phasedrift_3d/frames/f_354.ppm", w, h, rgb)
  } else if f == 355usize {
    return write_ppm("../10_phasedrift_3d/frames/f_355.ppm", w, h, rgb)
  } else if f == 356usize {
    return write_ppm("../10_phasedrift_3d/frames/f_356.ppm", w, h, rgb)
  } else if f == 357usize {
    return write_ppm("../10_phasedrift_3d/frames/f_357.ppm", w, h, rgb)
  } else if f == 358usize {
    return write_ppm("../10_phasedrift_3d/frames/f_358.ppm", w, h, rgb)
  } else if f == 359usize {
    return write_ppm("../10_phasedrift_3d/frames/f_359.ppm", w, h, rgb)
  } else if f == 360usize {
    return write_ppm("../10_phasedrift_3d/frames/f_360.ppm", w, h, rgb)
  } else if f == 361usize {
    return write_ppm("../10_phasedrift_3d/frames/f_361.ppm", w, h, rgb)
  } else if f == 362usize {
    return write_ppm("../10_phasedrift_3d/frames/f_362.ppm", w, h, rgb)
  } else if f == 363usize {
    return write_ppm("../10_phasedrift_3d/frames/f_363.ppm", w, h, rgb)
  } else if f == 364usize {
    return write_ppm("../10_phasedrift_3d/frames/f_364.ppm", w, h, rgb)
  } else if f == 365usize {
    return write_ppm("../10_phasedrift_3d/frames/f_365.ppm", w, h, rgb)
  } else if f == 366usize {
    return write_ppm("../10_phasedrift_3d/frames/f_366.ppm", w, h, rgb)
  } else if f == 367usize {
    return write_ppm("../10_phasedrift_3d/frames/f_367.ppm", w, h, rgb)
  } else if f == 368usize {
    return write_ppm("../10_phasedrift_3d/frames/f_368.ppm", w, h, rgb)
  } else if f == 369usize {
    return write_ppm("../10_phasedrift_3d/frames/f_369.ppm", w, h, rgb)
  } else if f == 370usize {
    return write_ppm("../10_phasedrift_3d/frames/f_370.ppm", w, h, rgb)
  } else if f == 371usize {
    return write_ppm("../10_phasedrift_3d/frames/f_371.ppm", w, h, rgb)
  } else if f == 372usize {
    return write_ppm("../10_phasedrift_3d/frames/f_372.ppm", w, h, rgb)
  } else if f == 373usize {
    return write_ppm("../10_phasedrift_3d/frames/f_373.ppm", w, h, rgb)
  } else if f == 374usize {
    return write_ppm("../10_phasedrift_3d/frames/f_374.ppm", w, h, rgb)
  } else if f == 375usize {
    return write_ppm("../10_phasedrift_3d/frames/f_375.ppm", w, h, rgb)
  } else if f == 376usize {
    return write_ppm("../10_phasedrift_3d/frames/f_376.ppm", w, h, rgb)
  } else if f == 377usize {
    return write_ppm("../10_phasedrift_3d/frames/f_377.ppm", w, h, rgb)
  } else if f == 378usize {
    return write_ppm("../10_phasedrift_3d/frames/f_378.ppm", w, h, rgb)
  } else if f == 379usize {
    return write_ppm("../10_phasedrift_3d/frames/f_379.ppm", w, h, rgb)
  } else if f == 380usize {
    return write_ppm("../10_phasedrift_3d/frames/f_380.ppm", w, h, rgb)
  } else if f == 381usize {
    return write_ppm("../10_phasedrift_3d/frames/f_381.ppm", w, h, rgb)
  } else if f == 382usize {
    return write_ppm("../10_phasedrift_3d/frames/f_382.ppm", w, h, rgb)
  } else if f == 383usize {
    return write_ppm("../10_phasedrift_3d/frames/f_383.ppm", w, h, rgb)
  } else if f == 384usize {
    return write_ppm("../10_phasedrift_3d/frames/f_384.ppm", w, h, rgb)
  } else if f == 385usize {
    return write_ppm("../10_phasedrift_3d/frames/f_385.ppm", w, h, rgb)
  } else if f == 386usize {
    return write_ppm("../10_phasedrift_3d/frames/f_386.ppm", w, h, rgb)
  } else if f == 387usize {
    return write_ppm("../10_phasedrift_3d/frames/f_387.ppm", w, h, rgb)
  } else if f == 388usize {
    return write_ppm("../10_phasedrift_3d/frames/f_388.ppm", w, h, rgb)
  } else if f == 389usize {
    return write_ppm("../10_phasedrift_3d/frames/f_389.ppm", w, h, rgb)
  } else if f == 390usize {
    return write_ppm("../10_phasedrift_3d/frames/f_390.ppm", w, h, rgb)
  } else if f == 391usize {
    return write_ppm("../10_phasedrift_3d/frames/f_391.ppm", w, h, rgb)
  } else if f == 392usize {
    return write_ppm("../10_phasedrift_3d/frames/f_392.ppm", w, h, rgb)
  } else if f == 393usize {
    return write_ppm("../10_phasedrift_3d/frames/f_393.ppm", w, h, rgb)
  } else if f == 394usize {
    return write_ppm("../10_phasedrift_3d/frames/f_394.ppm", w, h, rgb)
  } else if f == 395usize {
    return write_ppm("../10_phasedrift_3d/frames/f_395.ppm", w, h, rgb)
  } else if f == 396usize {
    return write_ppm("../10_phasedrift_3d/frames/f_396.ppm", w, h, rgb)
  } else if f == 397usize {
    return write_ppm("../10_phasedrift_3d/frames/f_397.ppm", w, h, rgb)
  } else if f == 398usize {
    return write_ppm("../10_phasedrift_3d/frames/f_398.ppm", w, h, rgb)
  } else if f == 399usize {
    return write_ppm("../10_phasedrift_3d/frames/f_399.ppm", w, h, rgb)
  } else if f == 400usize {
    return write_ppm("../10_phasedrift_3d/frames/f_400.ppm", w, h, rgb)
  } else if f == 401usize {
    return write_ppm("../10_phasedrift_3d/frames/f_401.ppm", w, h, rgb)
  } else if f == 402usize {
    return write_ppm("../10_phasedrift_3d/frames/f_402.ppm", w, h, rgb)
  } else if f == 403usize {
    return write_ppm("../10_phasedrift_3d/frames/f_403.ppm", w, h, rgb)
  } else if f == 404usize {
    return write_ppm("../10_phasedrift_3d/frames/f_404.ppm", w, h, rgb)
  } else if f == 405usize {
    return write_ppm("../10_phasedrift_3d/frames/f_405.ppm", w, h, rgb)
  } else if f == 406usize {
    return write_ppm("../10_phasedrift_3d/frames/f_406.ppm", w, h, rgb)
  } else if f == 407usize {
    return write_ppm("../10_phasedrift_3d/frames/f_407.ppm", w, h, rgb)
  } else if f == 408usize {
    return write_ppm("../10_phasedrift_3d/frames/f_408.ppm", w, h, rgb)
  } else if f == 409usize {
    return write_ppm("../10_phasedrift_3d/frames/f_409.ppm", w, h, rgb)
  } else if f == 410usize {
    return write_ppm("../10_phasedrift_3d/frames/f_410.ppm", w, h, rgb)
  } else if f == 411usize {
    return write_ppm("../10_phasedrift_3d/frames/f_411.ppm", w, h, rgb)
  } else if f == 412usize {
    return write_ppm("../10_phasedrift_3d/frames/f_412.ppm", w, h, rgb)
  } else if f == 413usize {
    return write_ppm("../10_phasedrift_3d/frames/f_413.ppm", w, h, rgb)
  } else if f == 414usize {
    return write_ppm("../10_phasedrift_3d/frames/f_414.ppm", w, h, rgb)
  } else if f == 415usize {
    return write_ppm("../10_phasedrift_3d/frames/f_415.ppm", w, h, rgb)
  } else if f == 416usize {
    return write_ppm("../10_phasedrift_3d/frames/f_416.ppm", w, h, rgb)
  } else if f == 417usize {
    return write_ppm("../10_phasedrift_3d/frames/f_417.ppm", w, h, rgb)
  } else if f == 418usize {
    return write_ppm("../10_phasedrift_3d/frames/f_418.ppm", w, h, rgb)
  } else if f == 419usize {
    return write_ppm("../10_phasedrift_3d/frames/f_419.ppm", w, h, rgb)
  } else if f == 420usize {
    return write_ppm("../10_phasedrift_3d/frames/f_420.ppm", w, h, rgb)
  } else if f == 421usize {
    return write_ppm("../10_phasedrift_3d/frames/f_421.ppm", w, h, rgb)
  } else if f == 422usize {
    return write_ppm("../10_phasedrift_3d/frames/f_422.ppm", w, h, rgb)
  } else if f == 423usize {
    return write_ppm("../10_phasedrift_3d/frames/f_423.ppm", w, h, rgb)
  } else if f == 424usize {
    return write_ppm("../10_phasedrift_3d/frames/f_424.ppm", w, h, rgb)
  } else if f == 425usize {
    return write_ppm("../10_phasedrift_3d/frames/f_425.ppm", w, h, rgb)
  } else if f == 426usize {
    return write_ppm("../10_phasedrift_3d/frames/f_426.ppm", w, h, rgb)
  } else if f == 427usize {
    return write_ppm("../10_phasedrift_3d/frames/f_427.ppm", w, h, rgb)
  } else if f == 428usize {
    return write_ppm("../10_phasedrift_3d/frames/f_428.ppm", w, h, rgb)
  } else if f == 429usize {
    return write_ppm("../10_phasedrift_3d/frames/f_429.ppm", w, h, rgb)
  } else if f == 430usize {
    return write_ppm("../10_phasedrift_3d/frames/f_430.ppm", w, h, rgb)
  } else if f == 431usize {
    return write_ppm("../10_phasedrift_3d/frames/f_431.ppm", w, h, rgb)
  } else if f == 432usize {
    return write_ppm("../10_phasedrift_3d/frames/f_432.ppm", w, h, rgb)
  } else if f == 433usize {
    return write_ppm("../10_phasedrift_3d/frames/f_433.ppm", w, h, rgb)
  } else if f == 434usize {
    return write_ppm("../10_phasedrift_3d/frames/f_434.ppm", w, h, rgb)
  } else if f == 435usize {
    return write_ppm("../10_phasedrift_3d/frames/f_435.ppm", w, h, rgb)
  } else if f == 436usize {
    return write_ppm("../10_phasedrift_3d/frames/f_436.ppm", w, h, rgb)
  } else if f == 437usize {
    return write_ppm("../10_phasedrift_3d/frames/f_437.ppm", w, h, rgb)
  } else if f == 438usize {
    return write_ppm("../10_phasedrift_3d/frames/f_438.ppm", w, h, rgb)
  } else if f == 439usize {
    return write_ppm("../10_phasedrift_3d/frames/f_439.ppm", w, h, rgb)
  } else if f == 440usize {
    return write_ppm("../10_phasedrift_3d/frames/f_440.ppm", w, h, rgb)
  } else if f == 441usize {
    return write_ppm("../10_phasedrift_3d/frames/f_441.ppm", w, h, rgb)
  } else if f == 442usize {
    return write_ppm("../10_phasedrift_3d/frames/f_442.ppm", w, h, rgb)
  } else if f == 443usize {
    return write_ppm("../10_phasedrift_3d/frames/f_443.ppm", w, h, rgb)
  } else if f == 444usize {
    return write_ppm("../10_phasedrift_3d/frames/f_444.ppm", w, h, rgb)
  } else if f == 445usize {
    return write_ppm("../10_phasedrift_3d/frames/f_445.ppm", w, h, rgb)
  } else if f == 446usize {
    return write_ppm("../10_phasedrift_3d/frames/f_446.ppm", w, h, rgb)
  } else if f == 447usize {
    return write_ppm("../10_phasedrift_3d/frames/f_447.ppm", w, h, rgb)
  } else if f == 448usize {
    return write_ppm("../10_phasedrift_3d/frames/f_448.ppm", w, h, rgb)
  } else if f == 449usize {
    return write_ppm("../10_phasedrift_3d/frames/f_449.ppm", w, h, rgb)
  } else if f == 450usize {
    return write_ppm("../10_phasedrift_3d/frames/f_450.ppm", w, h, rgb)
  } else if f == 451usize {
    return write_ppm("../10_phasedrift_3d/frames/f_451.ppm", w, h, rgb)
  } else if f == 452usize {
    return write_ppm("../10_phasedrift_3d/frames/f_452.ppm", w, h, rgb)
  } else if f == 453usize {
    return write_ppm("../10_phasedrift_3d/frames/f_453.ppm", w, h, rgb)
  } else if f == 454usize {
    return write_ppm("../10_phasedrift_3d/frames/f_454.ppm", w, h, rgb)
  } else if f == 455usize {
    return write_ppm("../10_phasedrift_3d/frames/f_455.ppm", w, h, rgb)
  } else if f == 456usize {
    return write_ppm("../10_phasedrift_3d/frames/f_456.ppm", w, h, rgb)
  } else if f == 457usize {
    return write_ppm("../10_phasedrift_3d/frames/f_457.ppm", w, h, rgb)
  } else if f == 458usize {
    return write_ppm("../10_phasedrift_3d/frames/f_458.ppm", w, h, rgb)
  } else if f == 459usize {
    return write_ppm("../10_phasedrift_3d/frames/f_459.ppm", w, h, rgb)
  } else if f == 460usize {
    return write_ppm("../10_phasedrift_3d/frames/f_460.ppm", w, h, rgb)
  } else if f == 461usize {
    return write_ppm("../10_phasedrift_3d/frames/f_461.ppm", w, h, rgb)
  } else if f == 462usize {
    return write_ppm("../10_phasedrift_3d/frames/f_462.ppm", w, h, rgb)
  } else if f == 463usize {
    return write_ppm("../10_phasedrift_3d/frames/f_463.ppm", w, h, rgb)
  } else if f == 464usize {
    return write_ppm("../10_phasedrift_3d/frames/f_464.ppm", w, h, rgb)
  } else if f == 465usize {
    return write_ppm("../10_phasedrift_3d/frames/f_465.ppm", w, h, rgb)
  } else if f == 466usize {
    return write_ppm("../10_phasedrift_3d/frames/f_466.ppm", w, h, rgb)
  } else if f == 467usize {
    return write_ppm("../10_phasedrift_3d/frames/f_467.ppm", w, h, rgb)
  } else if f == 468usize {
    return write_ppm("../10_phasedrift_3d/frames/f_468.ppm", w, h, rgb)
  } else if f == 469usize {
    return write_ppm("../10_phasedrift_3d/frames/f_469.ppm", w, h, rgb)
  } else if f == 470usize {
    return write_ppm("../10_phasedrift_3d/frames/f_470.ppm", w, h, rgb)
  } else if f == 471usize {
    return write_ppm("../10_phasedrift_3d/frames/f_471.ppm", w, h, rgb)
  } else if f == 472usize {
    return write_ppm("../10_phasedrift_3d/frames/f_472.ppm", w, h, rgb)
  } else if f == 473usize {
    return write_ppm("../10_phasedrift_3d/frames/f_473.ppm", w, h, rgb)
  } else if f == 474usize {
    return write_ppm("../10_phasedrift_3d/frames/f_474.ppm", w, h, rgb)
  } else if f == 475usize {
    return write_ppm("../10_phasedrift_3d/frames/f_475.ppm", w, h, rgb)
  } else if f == 476usize {
    return write_ppm("../10_phasedrift_3d/frames/f_476.ppm", w, h, rgb)
  } else if f == 477usize {
    return write_ppm("../10_phasedrift_3d/frames/f_477.ppm", w, h, rgb)
  } else if f == 478usize {
    return write_ppm("../10_phasedrift_3d/frames/f_478.ppm", w, h, rgb)
  } else if f == 479usize {
    return write_ppm("../10_phasedrift_3d/frames/f_479.ppm", w, h, rgb)
  } else if f == 480usize {
    return write_ppm("../10_phasedrift_3d/frames/f_480.ppm", w, h, rgb)
  } else if f == 481usize {
    return write_ppm("../10_phasedrift_3d/frames/f_481.ppm", w, h, rgb)
  } else if f == 482usize {
    return write_ppm("../10_phasedrift_3d/frames/f_482.ppm", w, h, rgb)
  } else if f == 483usize {
    return write_ppm("../10_phasedrift_3d/frames/f_483.ppm", w, h, rgb)
  } else if f == 484usize {
    return write_ppm("../10_phasedrift_3d/frames/f_484.ppm", w, h, rgb)
  } else if f == 485usize {
    return write_ppm("../10_phasedrift_3d/frames/f_485.ppm", w, h, rgb)
  } else if f == 486usize {
    return write_ppm("../10_phasedrift_3d/frames/f_486.ppm", w, h, rgb)
  } else if f == 487usize {
    return write_ppm("../10_phasedrift_3d/frames/f_487.ppm", w, h, rgb)
  } else if f == 488usize {
    return write_ppm("../10_phasedrift_3d/frames/f_488.ppm", w, h, rgb)
  } else if f == 489usize {
    return write_ppm("../10_phasedrift_3d/frames/f_489.ppm", w, h, rgb)
  } else if f == 490usize {
    return write_ppm("../10_phasedrift_3d/frames/f_490.ppm", w, h, rgb)
  } else if f == 491usize {
    return write_ppm("../10_phasedrift_3d/frames/f_491.ppm", w, h, rgb)
  } else if f == 492usize {
    return write_ppm("../10_phasedrift_3d/frames/f_492.ppm", w, h, rgb)
  } else if f == 493usize {
    return write_ppm("../10_phasedrift_3d/frames/f_493.ppm", w, h, rgb)
  } else if f == 494usize {
    return write_ppm("../10_phasedrift_3d/frames/f_494.ppm", w, h, rgb)
  } else if f == 495usize {
    return write_ppm("../10_phasedrift_3d/frames/f_495.ppm", w, h, rgb)
  } else if f == 496usize {
    return write_ppm("../10_phasedrift_3d/frames/f_496.ppm", w, h, rgb)
  } else if f == 497usize {
    return write_ppm("../10_phasedrift_3d/frames/f_497.ppm", w, h, rgb)
  } else if f == 498usize {
    return write_ppm("../10_phasedrift_3d/frames/f_498.ppm", w, h, rgb)
  } else if f == 499usize {
    return write_ppm("../10_phasedrift_3d/frames/f_499.ppm", w, h, rgb)
  } else if f == 500usize {
    return write_ppm("../10_phasedrift_3d/frames/f_500.ppm", w, h, rgb)
  } else if f == 501usize {
    return write_ppm("../10_phasedrift_3d/frames/f_501.ppm", w, h, rgb)
  } else if f == 502usize {
    return write_ppm("../10_phasedrift_3d/frames/f_502.ppm", w, h, rgb)
  } else if f == 503usize {
    return write_ppm("../10_phasedrift_3d/frames/f_503.ppm", w, h, rgb)
  } else if f == 504usize {
    return write_ppm("../10_phasedrift_3d/frames/f_504.ppm", w, h, rgb)
  } else if f == 505usize {
    return write_ppm("../10_phasedrift_3d/frames/f_505.ppm", w, h, rgb)
  } else if f == 506usize {
    return write_ppm("../10_phasedrift_3d/frames/f_506.ppm", w, h, rgb)
  } else if f == 507usize {
    return write_ppm("../10_phasedrift_3d/frames/f_507.ppm", w, h, rgb)
  } else if f == 508usize {
    return write_ppm("../10_phasedrift_3d/frames/f_508.ppm", w, h, rgb)
  } else if f == 509usize {
    return write_ppm("../10_phasedrift_3d/frames/f_509.ppm", w, h, rgb)
  } else if f == 510usize {
    return write_ppm("../10_phasedrift_3d/frames/f_510.ppm", w, h, rgb)
  } else if f == 511usize {
    return write_ppm("../10_phasedrift_3d/frames/f_511.ppm", w, h, rgb)
  } else if f == 512usize {
    return write_ppm("../10_phasedrift_3d/frames/f_512.ppm", w, h, rgb)
  } else if f == 513usize {
    return write_ppm("../10_phasedrift_3d/frames/f_513.ppm", w, h, rgb)
  } else if f == 514usize {
    return write_ppm("../10_phasedrift_3d/frames/f_514.ppm", w, h, rgb)
  } else if f == 515usize {
    return write_ppm("../10_phasedrift_3d/frames/f_515.ppm", w, h, rgb)
  } else if f == 516usize {
    return write_ppm("../10_phasedrift_3d/frames/f_516.ppm", w, h, rgb)
  } else if f == 517usize {
    return write_ppm("../10_phasedrift_3d/frames/f_517.ppm", w, h, rgb)
  } else if f == 518usize {
    return write_ppm("../10_phasedrift_3d/frames/f_518.ppm", w, h, rgb)
  } else if f == 519usize {
    return write_ppm("../10_phasedrift_3d/frames/f_519.ppm", w, h, rgb)
  } else if f == 520usize {
    return write_ppm("../10_phasedrift_3d/frames/f_520.ppm", w, h, rgb)
  } else if f == 521usize {
    return write_ppm("../10_phasedrift_3d/frames/f_521.ppm", w, h, rgb)
  } else if f == 522usize {
    return write_ppm("../10_phasedrift_3d/frames/f_522.ppm", w, h, rgb)
  } else if f == 523usize {
    return write_ppm("../10_phasedrift_3d/frames/f_523.ppm", w, h, rgb)
  } else if f == 524usize {
    return write_ppm("../10_phasedrift_3d/frames/f_524.ppm", w, h, rgb)
  } else if f == 525usize {
    return write_ppm("../10_phasedrift_3d/frames/f_525.ppm", w, h, rgb)
  } else if f == 526usize {
    return write_ppm("../10_phasedrift_3d/frames/f_526.ppm", w, h, rgb)
  } else if f == 527usize {
    return write_ppm("../10_phasedrift_3d/frames/f_527.ppm", w, h, rgb)
  } else if f == 528usize {
    return write_ppm("../10_phasedrift_3d/frames/f_528.ppm", w, h, rgb)
  } else if f == 529usize {
    return write_ppm("../10_phasedrift_3d/frames/f_529.ppm", w, h, rgb)
  } else if f == 530usize {
    return write_ppm("../10_phasedrift_3d/frames/f_530.ppm", w, h, rgb)
  } else if f == 531usize {
    return write_ppm("../10_phasedrift_3d/frames/f_531.ppm", w, h, rgb)
  } else if f == 532usize {
    return write_ppm("../10_phasedrift_3d/frames/f_532.ppm", w, h, rgb)
  } else if f == 533usize {
    return write_ppm("../10_phasedrift_3d/frames/f_533.ppm", w, h, rgb)
  } else if f == 534usize {
    return write_ppm("../10_phasedrift_3d/frames/f_534.ppm", w, h, rgb)
  } else if f == 535usize {
    return write_ppm("../10_phasedrift_3d/frames/f_535.ppm", w, h, rgb)
  } else if f == 536usize {
    return write_ppm("../10_phasedrift_3d/frames/f_536.ppm", w, h, rgb)
  } else if f == 537usize {
    return write_ppm("../10_phasedrift_3d/frames/f_537.ppm", w, h, rgb)
  } else if f == 538usize {
    return write_ppm("../10_phasedrift_3d/frames/f_538.ppm", w, h, rgb)
  } else if f == 539usize {
    return write_ppm("../10_phasedrift_3d/frames/f_539.ppm", w, h, rgb)
  } else if f == 540usize {
    return write_ppm("../10_phasedrift_3d/frames/f_540.ppm", w, h, rgb)
  } else if f == 541usize {
    return write_ppm("../10_phasedrift_3d/frames/f_541.ppm", w, h, rgb)
  } else if f == 542usize {
    return write_ppm("../10_phasedrift_3d/frames/f_542.ppm", w, h, rgb)
  } else if f == 543usize {
    return write_ppm("../10_phasedrift_3d/frames/f_543.ppm", w, h, rgb)
  } else if f == 544usize {
    return write_ppm("../10_phasedrift_3d/frames/f_544.ppm", w, h, rgb)
  } else if f == 545usize {
    return write_ppm("../10_phasedrift_3d/frames/f_545.ppm", w, h, rgb)
  } else if f == 546usize {
    return write_ppm("../10_phasedrift_3d/frames/f_546.ppm", w, h, rgb)
  } else if f == 547usize {
    return write_ppm("../10_phasedrift_3d/frames/f_547.ppm", w, h, rgb)
  } else if f == 548usize {
    return write_ppm("../10_phasedrift_3d/frames/f_548.ppm", w, h, rgb)
  } else if f == 549usize {
    return write_ppm("../10_phasedrift_3d/frames/f_549.ppm", w, h, rgb)
  } else if f == 550usize {
    return write_ppm("../10_phasedrift_3d/frames/f_550.ppm", w, h, rgb)
  } else if f == 551usize {
    return write_ppm("../10_phasedrift_3d/frames/f_551.ppm", w, h, rgb)
  } else if f == 552usize {
    return write_ppm("../10_phasedrift_3d/frames/f_552.ppm", w, h, rgb)
  } else if f == 553usize {
    return write_ppm("../10_phasedrift_3d/frames/f_553.ppm", w, h, rgb)
  } else if f == 554usize {
    return write_ppm("../10_phasedrift_3d/frames/f_554.ppm", w, h, rgb)
  } else if f == 555usize {
    return write_ppm("../10_phasedrift_3d/frames/f_555.ppm", w, h, rgb)
  } else if f == 556usize {
    return write_ppm("../10_phasedrift_3d/frames/f_556.ppm", w, h, rgb)
  } else if f == 557usize {
    return write_ppm("../10_phasedrift_3d/frames/f_557.ppm", w, h, rgb)
  } else if f == 558usize {
    return write_ppm("../10_phasedrift_3d/frames/f_558.ppm", w, h, rgb)
  } else if f == 559usize {
    return write_ppm("../10_phasedrift_3d/frames/f_559.ppm", w, h, rgb)
  } else if f == 560usize {
    return write_ppm("../10_phasedrift_3d/frames/f_560.ppm", w, h, rgb)
  } else if f == 561usize {
    return write_ppm("../10_phasedrift_3d/frames/f_561.ppm", w, h, rgb)
  } else if f == 562usize {
    return write_ppm("../10_phasedrift_3d/frames/f_562.ppm", w, h, rgb)
  } else if f == 563usize {
    return write_ppm("../10_phasedrift_3d/frames/f_563.ppm", w, h, rgb)
  } else if f == 564usize {
    return write_ppm("../10_phasedrift_3d/frames/f_564.ppm", w, h, rgb)
  } else if f == 565usize {
    return write_ppm("../10_phasedrift_3d/frames/f_565.ppm", w, h, rgb)
  } else if f == 566usize {
    return write_ppm("../10_phasedrift_3d/frames/f_566.ppm", w, h, rgb)
  } else if f == 567usize {
    return write_ppm("../10_phasedrift_3d/frames/f_567.ppm", w, h, rgb)
  } else if f == 568usize {
    return write_ppm("../10_phasedrift_3d/frames/f_568.ppm", w, h, rgb)
  } else if f == 569usize {
    return write_ppm("../10_phasedrift_3d/frames/f_569.ppm", w, h, rgb)
  } else if f == 570usize {
    return write_ppm("../10_phasedrift_3d/frames/f_570.ppm", w, h, rgb)
  } else if f == 571usize {
    return write_ppm("../10_phasedrift_3d/frames/f_571.ppm", w, h, rgb)
  } else if f == 572usize {
    return write_ppm("../10_phasedrift_3d/frames/f_572.ppm", w, h, rgb)
  } else if f == 573usize {
    return write_ppm("../10_phasedrift_3d/frames/f_573.ppm", w, h, rgb)
  } else if f == 574usize {
    return write_ppm("../10_phasedrift_3d/frames/f_574.ppm", w, h, rgb)
  } else if f == 575usize {
    return write_ppm("../10_phasedrift_3d/frames/f_575.ppm", w, h, rgb)
  } else if f == 576usize {
    return write_ppm("../10_phasedrift_3d/frames/f_576.ppm", w, h, rgb)
  } else if f == 577usize {
    return write_ppm("../10_phasedrift_3d/frames/f_577.ppm", w, h, rgb)
  } else if f == 578usize {
    return write_ppm("../10_phasedrift_3d/frames/f_578.ppm", w, h, rgb)
  } else if f == 579usize {
    return write_ppm("../10_phasedrift_3d/frames/f_579.ppm", w, h, rgb)
  } else if f == 580usize {
    return write_ppm("../10_phasedrift_3d/frames/f_580.ppm", w, h, rgb)
  } else if f == 581usize {
    return write_ppm("../10_phasedrift_3d/frames/f_581.ppm", w, h, rgb)
  } else if f == 582usize {
    return write_ppm("../10_phasedrift_3d/frames/f_582.ppm", w, h, rgb)
  } else if f == 583usize {
    return write_ppm("../10_phasedrift_3d/frames/f_583.ppm", w, h, rgb)
  } else if f == 584usize {
    return write_ppm("../10_phasedrift_3d/frames/f_584.ppm", w, h, rgb)
  } else if f == 585usize {
    return write_ppm("../10_phasedrift_3d/frames/f_585.ppm", w, h, rgb)
  } else if f == 586usize {
    return write_ppm("../10_phasedrift_3d/frames/f_586.ppm", w, h, rgb)
  } else if f == 587usize {
    return write_ppm("../10_phasedrift_3d/frames/f_587.ppm", w, h, rgb)
  } else if f == 588usize {
    return write_ppm("../10_phasedrift_3d/frames/f_588.ppm", w, h, rgb)
  } else if f == 589usize {
    return write_ppm("../10_phasedrift_3d/frames/f_589.ppm", w, h, rgb)
  } else if f == 590usize {
    return write_ppm("../10_phasedrift_3d/frames/f_590.ppm", w, h, rgb)
  } else if f == 591usize {
    return write_ppm("../10_phasedrift_3d/frames/f_591.ppm", w, h, rgb)
  } else if f == 592usize {
    return write_ppm("../10_phasedrift_3d/frames/f_592.ppm", w, h, rgb)
  } else if f == 593usize {
    return write_ppm("../10_phasedrift_3d/frames/f_593.ppm", w, h, rgb)
  } else if f == 594usize {
    return write_ppm("../10_phasedrift_3d/frames/f_594.ppm", w, h, rgb)
  } else if f == 595usize {
    return write_ppm("../10_phasedrift_3d/frames/f_595.ppm", w, h, rgb)
  } else if f == 596usize {
    return write_ppm("../10_phasedrift_3d/frames/f_596.ppm", w, h, rgb)
  } else if f == 597usize {
    return write_ppm("../10_phasedrift_3d/frames/f_597.ppm", w, h, rgb)
  } else if f == 598usize {
    return write_ppm("../10_phasedrift_3d/frames/f_598.ppm", w, h, rgb)
  } else if f == 599usize {
    return write_ppm("../10_phasedrift_3d/frames/f_599.ppm", w, h, rgb)
  } else if f == 600usize {
    return write_ppm("../10_phasedrift_3d/frames/f_600.ppm", w, h, rgb)
  } else if f == 601usize {
    return write_ppm("../10_phasedrift_3d/frames/f_601.ppm", w, h, rgb)
  } else if f == 602usize {
    return write_ppm("../10_phasedrift_3d/frames/f_602.ppm", w, h, rgb)
  } else if f == 603usize {
    return write_ppm("../10_phasedrift_3d/frames/f_603.ppm", w, h, rgb)
  } else if f == 604usize {
    return write_ppm("../10_phasedrift_3d/frames/f_604.ppm", w, h, rgb)
  } else if f == 605usize {
    return write_ppm("../10_phasedrift_3d/frames/f_605.ppm", w, h, rgb)
  } else if f == 606usize {
    return write_ppm("../10_phasedrift_3d/frames/f_606.ppm", w, h, rgb)
  } else if f == 607usize {
    return write_ppm("../10_phasedrift_3d/frames/f_607.ppm", w, h, rgb)
  } else if f == 608usize {
    return write_ppm("../10_phasedrift_3d/frames/f_608.ppm", w, h, rgb)
  } else if f == 609usize {
    return write_ppm("../10_phasedrift_3d/frames/f_609.ppm", w, h, rgb)
  } else if f == 610usize {
    return write_ppm("../10_phasedrift_3d/frames/f_610.ppm", w, h, rgb)
  } else if f == 611usize {
    return write_ppm("../10_phasedrift_3d/frames/f_611.ppm", w, h, rgb)
  } else if f == 612usize {
    return write_ppm("../10_phasedrift_3d/frames/f_612.ppm", w, h, rgb)
  } else if f == 613usize {
    return write_ppm("../10_phasedrift_3d/frames/f_613.ppm", w, h, rgb)
  } else if f == 614usize {
    return write_ppm("../10_phasedrift_3d/frames/f_614.ppm", w, h, rgb)
  } else if f == 615usize {
    return write_ppm("../10_phasedrift_3d/frames/f_615.ppm", w, h, rgb)
  } else if f == 616usize {
    return write_ppm("../10_phasedrift_3d/frames/f_616.ppm", w, h, rgb)
  } else if f == 617usize {
    return write_ppm("../10_phasedrift_3d/frames/f_617.ppm", w, h, rgb)
  } else if f == 618usize {
    return write_ppm("../10_phasedrift_3d/frames/f_618.ppm", w, h, rgb)
  } else if f == 619usize {
    return write_ppm("../10_phasedrift_3d/frames/f_619.ppm", w, h, rgb)
  } else if f == 620usize {
    return write_ppm("../10_phasedrift_3d/frames/f_620.ppm", w, h, rgb)
  } else if f == 621usize {
    return write_ppm("../10_phasedrift_3d/frames/f_621.ppm", w, h, rgb)
  } else if f == 622usize {
    return write_ppm("../10_phasedrift_3d/frames/f_622.ppm", w, h, rgb)
  } else if f == 623usize {
    return write_ppm("../10_phasedrift_3d/frames/f_623.ppm", w, h, rgb)
  } else if f == 624usize {
    return write_ppm("../10_phasedrift_3d/frames/f_624.ppm", w, h, rgb)
  } else if f == 625usize {
    return write_ppm("../10_phasedrift_3d/frames/f_625.ppm", w, h, rgb)
  } else if f == 626usize {
    return write_ppm("../10_phasedrift_3d/frames/f_626.ppm", w, h, rgb)
  } else if f == 627usize {
    return write_ppm("../10_phasedrift_3d/frames/f_627.ppm", w, h, rgb)
  } else if f == 628usize {
    return write_ppm("../10_phasedrift_3d/frames/f_628.ppm", w, h, rgb)
  } else if f == 629usize {
    return write_ppm("../10_phasedrift_3d/frames/f_629.ppm", w, h, rgb)
  } else if f == 630usize {
    return write_ppm("../10_phasedrift_3d/frames/f_630.ppm", w, h, rgb)
  } else if f == 631usize {
    return write_ppm("../10_phasedrift_3d/frames/f_631.ppm", w, h, rgb)
  } else if f == 632usize {
    return write_ppm("../10_phasedrift_3d/frames/f_632.ppm", w, h, rgb)
  } else if f == 633usize {
    return write_ppm("../10_phasedrift_3d/frames/f_633.ppm", w, h, rgb)
  } else if f == 634usize {
    return write_ppm("../10_phasedrift_3d/frames/f_634.ppm", w, h, rgb)
  } else if f == 635usize {
    return write_ppm("../10_phasedrift_3d/frames/f_635.ppm", w, h, rgb)
  } else if f == 636usize {
    return write_ppm("../10_phasedrift_3d/frames/f_636.ppm", w, h, rgb)
  } else if f == 637usize {
    return write_ppm("../10_phasedrift_3d/frames/f_637.ppm", w, h, rgb)
  } else if f == 638usize {
    return write_ppm("../10_phasedrift_3d/frames/f_638.ppm", w, h, rgb)
  } else if f == 639usize {
    return write_ppm("../10_phasedrift_3d/frames/f_639.ppm", w, h, rgb)
  } else if f == 640usize {
    return write_ppm("../10_phasedrift_3d/frames/f_640.ppm", w, h, rgb)
  } else if f == 641usize {
    return write_ppm("../10_phasedrift_3d/frames/f_641.ppm", w, h, rgb)
  } else if f == 642usize {
    return write_ppm("../10_phasedrift_3d/frames/f_642.ppm", w, h, rgb)
  } else if f == 643usize {
    return write_ppm("../10_phasedrift_3d/frames/f_643.ppm", w, h, rgb)
  } else if f == 644usize {
    return write_ppm("../10_phasedrift_3d/frames/f_644.ppm", w, h, rgb)
  } else if f == 645usize {
    return write_ppm("../10_phasedrift_3d/frames/f_645.ppm", w, h, rgb)
  } else if f == 646usize {
    return write_ppm("../10_phasedrift_3d/frames/f_646.ppm", w, h, rgb)
  } else if f == 647usize {
    return write_ppm("../10_phasedrift_3d/frames/f_647.ppm", w, h, rgb)
  } else if f == 648usize {
    return write_ppm("../10_phasedrift_3d/frames/f_648.ppm", w, h, rgb)
  } else if f == 649usize {
    return write_ppm("../10_phasedrift_3d/frames/f_649.ppm", w, h, rgb)
  } else if f == 650usize {
    return write_ppm("../10_phasedrift_3d/frames/f_650.ppm", w, h, rgb)
  } else if f == 651usize {
    return write_ppm("../10_phasedrift_3d/frames/f_651.ppm", w, h, rgb)
  } else if f == 652usize {
    return write_ppm("../10_phasedrift_3d/frames/f_652.ppm", w, h, rgb)
  } else if f == 653usize {
    return write_ppm("../10_phasedrift_3d/frames/f_653.ppm", w, h, rgb)
  } else if f == 654usize {
    return write_ppm("../10_phasedrift_3d/frames/f_654.ppm", w, h, rgb)
  } else if f == 655usize {
    return write_ppm("../10_phasedrift_3d/frames/f_655.ppm", w, h, rgb)
  } else if f == 656usize {
    return write_ppm("../10_phasedrift_3d/frames/f_656.ppm", w, h, rgb)
  } else if f == 657usize {
    return write_ppm("../10_phasedrift_3d/frames/f_657.ppm", w, h, rgb)
  } else if f == 658usize {
    return write_ppm("../10_phasedrift_3d/frames/f_658.ppm", w, h, rgb)
  } else if f == 659usize {
    return write_ppm("../10_phasedrift_3d/frames/f_659.ppm", w, h, rgb)
  } else if f == 660usize {
    return write_ppm("../10_phasedrift_3d/frames/f_660.ppm", w, h, rgb)
  } else if f == 661usize {
    return write_ppm("../10_phasedrift_3d/frames/f_661.ppm", w, h, rgb)
  } else if f == 662usize {
    return write_ppm("../10_phasedrift_3d/frames/f_662.ppm", w, h, rgb)
  } else if f == 663usize {
    return write_ppm("../10_phasedrift_3d/frames/f_663.ppm", w, h, rgb)
  } else if f == 664usize {
    return write_ppm("../10_phasedrift_3d/frames/f_664.ppm", w, h, rgb)
  } else if f == 665usize {
    return write_ppm("../10_phasedrift_3d/frames/f_665.ppm", w, h, rgb)
  } else if f == 666usize {
    return write_ppm("../10_phasedrift_3d/frames/f_666.ppm", w, h, rgb)
  } else if f == 667usize {
    return write_ppm("../10_phasedrift_3d/frames/f_667.ppm", w, h, rgb)
  } else if f == 668usize {
    return write_ppm("../10_phasedrift_3d/frames/f_668.ppm", w, h, rgb)
  } else if f == 669usize {
    return write_ppm("../10_phasedrift_3d/frames/f_669.ppm", w, h, rgb)
  } else if f == 670usize {
    return write_ppm("../10_phasedrift_3d/frames/f_670.ppm", w, h, rgb)
  } else if f == 671usize {
    return write_ppm("../10_phasedrift_3d/frames/f_671.ppm", w, h, rgb)
  } else if f == 672usize {
    return write_ppm("../10_phasedrift_3d/frames/f_672.ppm", w, h, rgb)
  } else if f == 673usize {
    return write_ppm("../10_phasedrift_3d/frames/f_673.ppm", w, h, rgb)
  } else if f == 674usize {
    return write_ppm("../10_phasedrift_3d/frames/f_674.ppm", w, h, rgb)
  } else if f == 675usize {
    return write_ppm("../10_phasedrift_3d/frames/f_675.ppm", w, h, rgb)
  } else if f == 676usize {
    return write_ppm("../10_phasedrift_3d/frames/f_676.ppm", w, h, rgb)
  } else if f == 677usize {
    return write_ppm("../10_phasedrift_3d/frames/f_677.ppm", w, h, rgb)
  } else if f == 678usize {
    return write_ppm("../10_phasedrift_3d/frames/f_678.ppm", w, h, rgb)
  } else if f == 679usize {
    return write_ppm("../10_phasedrift_3d/frames/f_679.ppm", w, h, rgb)
  } else if f == 680usize {
    return write_ppm("../10_phasedrift_3d/frames/f_680.ppm", w, h, rgb)
  } else if f == 681usize {
    return write_ppm("../10_phasedrift_3d/frames/f_681.ppm", w, h, rgb)
  } else if f == 682usize {
    return write_ppm("../10_phasedrift_3d/frames/f_682.ppm", w, h, rgb)
  } else if f == 683usize {
    return write_ppm("../10_phasedrift_3d/frames/f_683.ppm", w, h, rgb)
  } else if f == 684usize {
    return write_ppm("../10_phasedrift_3d/frames/f_684.ppm", w, h, rgb)
  } else if f == 685usize {
    return write_ppm("../10_phasedrift_3d/frames/f_685.ppm", w, h, rgb)
  } else if f == 686usize {
    return write_ppm("../10_phasedrift_3d/frames/f_686.ppm", w, h, rgb)
  } else if f == 687usize {
    return write_ppm("../10_phasedrift_3d/frames/f_687.ppm", w, h, rgb)
  } else if f == 688usize {
    return write_ppm("../10_phasedrift_3d/frames/f_688.ppm", w, h, rgb)
  } else if f == 689usize {
    return write_ppm("../10_phasedrift_3d/frames/f_689.ppm", w, h, rgb)
  } else if f == 690usize {
    return write_ppm("../10_phasedrift_3d/frames/f_690.ppm", w, h, rgb)
  } else if f == 691usize {
    return write_ppm("../10_phasedrift_3d/frames/f_691.ppm", w, h, rgb)
  } else if f == 692usize {
    return write_ppm("../10_phasedrift_3d/frames/f_692.ppm", w, h, rgb)
  } else if f == 693usize {
    return write_ppm("../10_phasedrift_3d/frames/f_693.ppm", w, h, rgb)
  } else if f == 694usize {
    return write_ppm("../10_phasedrift_3d/frames/f_694.ppm", w, h, rgb)
  } else if f == 695usize {
    return write_ppm("../10_phasedrift_3d/frames/f_695.ppm", w, h, rgb)
  } else if f == 696usize {
    return write_ppm("../10_phasedrift_3d/frames/f_696.ppm", w, h, rgb)
  } else if f == 697usize {
    return write_ppm("../10_phasedrift_3d/frames/f_697.ppm", w, h, rgb)
  } else if f == 698usize {
    return write_ppm("../10_phasedrift_3d/frames/f_698.ppm", w, h, rgb)
  } else if f == 699usize {
    return write_ppm("../10_phasedrift_3d/frames/f_699.ppm", w, h, rgb)
  } else if f == 700usize {
    return write_ppm("../10_phasedrift_3d/frames/f_700.ppm", w, h, rgb)
  } else if f == 701usize {
    return write_ppm("../10_phasedrift_3d/frames/f_701.ppm", w, h, rgb)
  } else if f == 702usize {
    return write_ppm("../10_phasedrift_3d/frames/f_702.ppm", w, h, rgb)
  } else if f == 703usize {
    return write_ppm("../10_phasedrift_3d/frames/f_703.ppm", w, h, rgb)
  } else if f == 704usize {
    return write_ppm("../10_phasedrift_3d/frames/f_704.ppm", w, h, rgb)
  } else if f == 705usize {
    return write_ppm("../10_phasedrift_3d/frames/f_705.ppm", w, h, rgb)
  } else if f == 706usize {
    return write_ppm("../10_phasedrift_3d/frames/f_706.ppm", w, h, rgb)
  } else if f == 707usize {
    return write_ppm("../10_phasedrift_3d/frames/f_707.ppm", w, h, rgb)
  } else if f == 708usize {
    return write_ppm("../10_phasedrift_3d/frames/f_708.ppm", w, h, rgb)
  } else if f == 709usize {
    return write_ppm("../10_phasedrift_3d/frames/f_709.ppm", w, h, rgb)
  } else if f == 710usize {
    return write_ppm("../10_phasedrift_3d/frames/f_710.ppm", w, h, rgb)
  } else if f == 711usize {
    return write_ppm("../10_phasedrift_3d/frames/f_711.ppm", w, h, rgb)
  } else if f == 712usize {
    return write_ppm("../10_phasedrift_3d/frames/f_712.ppm", w, h, rgb)
  } else if f == 713usize {
    return write_ppm("../10_phasedrift_3d/frames/f_713.ppm", w, h, rgb)
  } else if f == 714usize {
    return write_ppm("../10_phasedrift_3d/frames/f_714.ppm", w, h, rgb)
  } else if f == 715usize {
    return write_ppm("../10_phasedrift_3d/frames/f_715.ppm", w, h, rgb)
  } else if f == 716usize {
    return write_ppm("../10_phasedrift_3d/frames/f_716.ppm", w, h, rgb)
  } else if f == 717usize {
    return write_ppm("../10_phasedrift_3d/frames/f_717.ppm", w, h, rgb)
  } else if f == 718usize {
    return write_ppm("../10_phasedrift_3d/frames/f_718.ppm", w, h, rgb)
  } else if f == 719usize {
    return write_ppm("../10_phasedrift_3d/frames/f_719.ppm", w, h, rgb)
  }
  0i32
}

fn main() -> i32 {
  let w: usize = 1280usize
  let h: usize = 720usize
  region vid {
    let mut rgb = alloc<u8>(w * h * 3usize) in vid
    let mut zbuf = alloc<f32>(w * h) in vid
    let t0: u64 = now_ns()
    for f in 0usize..720usize {
      render_frame(rgb, zbuf, w, h, f)
      let _w: i32 = save_frame_ppm(f, w, h, rgb)
      if f == 450usize {
        let _wh: i32 = write_ppm("../10_phasedrift_3d/renders/phasedrift_3d_hero.ppm", w, h, rgb)
      }
    }
    let t1: u64 = now_ns()
    let ms: f64 = (t1 - t0) as f64 / 1000000.0f64
    print_str("[PhaseDrift 3D Video] Rendered 720 frames (1280x720) in ms:")
    print_f64(ms)
    print_str("  avg_fps:")
    print_f64(720000.0f64 / (ms + 0.001f64))
  }
  0i32
}
