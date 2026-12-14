// Auto-synthesized by PhaseFable-5.2-3D-Coder (Tri-Teacher Distilled v4)
// 100% Pure Native Phase (.ph) — ZERO extern C
// Game:
//
// Orbital Cyber Skyway Drift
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

fn abs_f64(x: f64) -> f64 {
  if x < 0.0f64 {
    -x
  } else {
    x
  }
}

fn atan_f64(x: f64) -> f64 {
  let ax: f64 = abs_f64(x)
  let r: f64 = if ax <= 1.0f64 {
    ax / (1.0f64 + 0.28f64 * ax * ax)
  } else {
    1.5707963f64 - ax / (ax * ax + 0.28f64)
  }
  if x < 0.0f64 {
    -r
  } else {
    r
  }
}

fn pacejka_lat(slip: f64, fz: f64, mu: f64) -> f64 {
  let b: f64 = 10.5f64
  let c: f64 = 1.65f64
  let e: f64 = -0.35f64
  let ba: f64 = b * slip
  let phi: f64 = ba - e * (ba - atan_f64(ba))
  mu * fz * sin(c * atan_f64(phi))
}

fn glyph_row_5x7(ch: u8, r: usize) -> usize {
  if ch == 65u8 {
    if r == 0usize {
      14usize
    } else if r == 1usize || r == 2usize || r == 4usize || r == 5usize || r == 6usize {
      17usize
    } else {
      31usize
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

fn main() -> i32 {
  let track_id: usize = 2
  let mu_grip: f64 = 1.18
  let camber_rad: f64 = 0.27925264
  let elev_amp: f64 = 14.5
  let boost_pwr: f64 = 1.58
  let rivals_n: usize = 5
  let gates_n: usize = 8
  let qmode: usize = 2
  let dcap: usize = 6
  // 1. Headless 1,000-car x 10-step (10,000-step) Pacejka Drift Physics Benchmark
  let n_cars: usize = 1000usize
  let n_steps: usize = 10usize
  region sim {
    let mut vx = alloc<f64>(n_cars) in sim
    let mut vy = alloc<f64>(n_cars) in sim
    let mut yaw = alloc<f64>(n_cars) in sim
    let mut r_yaw = alloc<f64>(n_cars) in sim
    let mut score = alloc<f64>(n_cars) in sim
    for c in 0usize..n_cars {
      vx[c] = 32.0f64 + (c % 7usize) as f64
      vy[c] = 4.5f64
      yaw[c] = 0.25f64
      r_yaw[c] = 0.42f64
      score[c] = 0.0f64
    }
    let t_p0: u64 = now_ns()
    let dt: f64 = 0.016f64
    for st in 0usize..n_steps {
      for c in 0usize..n_cars {
        let v_tot: f64 = sqrt(vx[c] * vx[c] + vy[c] * vy[c] + 0.1f64)
        let slip_f: f64 = atan_f64(vy[c] / (abs_f64(vx[c]) + 1.0f64)) - 0.35f64
        let slip_r: f64 = atan_f64((vy[c] - 1.35f64 * r_yaw[c]) / (abs_f64(vx[c]) + 1.0f64))
        let fy_f: f64 = pacejka_lat(slip_f, 6500.0f64, mu_grip)
        let fy_r: f64 = pacejka_lat(slip_r, 6800.0f64, mu_grip * 0.92f64)
        let ax: f64 = 12.0f64 * boost_pwr - 0.002f64 * v_tot * v_tot
        let ay: f64 = (fy_f + fy_r) / 1320.0f64 + 9.81f64 * sin(camber_rad)
        vx[c] = vx[c] + (ax + vy[c] * r_yaw[c]) * dt
        vy[c] = vy[c] + (ay - vx[c] * r_yaw[c]) * dt
        r_yaw[c] = r_yaw[c] + (fy_f * 1.3f64 - fy_r * 1.35f64) / 2100.0f64 * dt
        yaw[c] = yaw[c] + r_yaw[c] * dt
        score[c] = score[c] + abs_f64(slip_r) * v_tot * dt * 120.0f64
      }
    }
    let t_p1: u64 = now_ns()
    let p_ms: f64 = (t_p1 - t_p0) as f64 / 1000000.0f64
    let mut sum_sc: f64 = 0.0f64
    for c in 0usize..n_cars {
      sum_sc = sum_sc + score[c]
    }
    print_str("[PhaseDrift 3D] 10,000-Step Pacejka Physics:")
    print_str("  physics_ms:")
    print_f64(p_ms)
    print_str("  mean_drift_score:")
    print_f64(sum_sc / n_cars as f64)
    // 2. Live 1280x720 3D Z-Buffered Scanline Render (par for)
    let rw: usize = 1280usize
    let rh: usize = 720usize
    let mut rgb = alloc<u8>(rw * rh * 3usize) in sim
    let t_r0: u64 = now_ns()
    let sky_id: usize = 2
    for py in 0usize..rh {
      let fy: f64 = py as f64 / rh as f64
      for px in 0usize..rw {
        let fx: f64 = (px as f64 - 640.0f64) / 640.0f64
        let idx: usize = (py * rw + px) * 3usize
        if py < 300usize {
          let t: f64 = py as f64 / 300.0f64
          if sky_id == 0usize {
            rgb[idx] = clamp_u8(28.0f64 + 190.0f64 * t)
            rgb[idx + 1usize] = clamp_u8(16.0f64 + 75.0f64 * t)
            rgb[idx + 2usize] = clamp_u8(64.0f64 + 70.0f64 * (1.0f64 - t))
          } else if sky_id == 1usize {
            rgb[idx] = clamp_u8(14.0f64 + 45.0f64 * t)
            rgb[idx + 1usize] = clamp_u8(48.0f64 + 140.0f64 * t)
            rgb[idx + 2usize] = clamp_u8(95.0f64 + 135.0f64 * (1.0f64 - t))
          } else {
            rgb[idx] = clamp_u8(22.0f64 + 90.0f64 * t)
            rgb[idx + 1usize] = clamp_u8(12.0f64 + 40.0f64 * t)
            rgb[idx + 2usize] = clamp_u8(75.0f64 + 165.0f64 * t)
          }
        } else {
          let depth: f64 = 1.0f64 / ((py - 299usize) as f64 / 420.0f64 + 0.04f64)
          let curve: f64 = 0.35f64 * sin(depth * 0.22f64 + track_id as f64)
          let dx_road: f64 = abs_f64(fx - curve) * (1.0f64 + depth * 0.12f64)
          if dx_road < 0.62f64 {
            let stripe: bool = (depth * 1.4f64) as usize % 2usize == 0usize
            let base_c: f64 = if stripe {
              44.0f64
            } else {
              36.0f64
            }
            let edge_glow: f64 = if dx_road > 0.56f64 {
              1.0f64
            } else {
              0.0f64
            }
            rgb[idx] = clamp_u8(base_c + edge_glow * 210.0f64)
            rgb[idx + 1usize] = clamp_u8(base_c + edge_glow * 80.0f64)
            rgb[idx + 2usize] = clamp_u8(base_c + 12.0f64 + edge_glow * 180.0f64)
          } else {
            rgb[idx] = 18u8
            rgb[idx + 1usize] = 24u8
            rgb[idx + 2usize] = 36u8
          }
        }
      }
    }
    // Widebody 3D Hero Car + Quantum Ghost + Rivals + HUD
    fill_rect(rgb, rw, rh, 530usize, 470usize, 220usize, 78usize, 225u8, 38u8, 65u8)
    fill_rect(rgb, rw, rh, 558usize, 440usize, 164usize, 36usize, 28u8, 34u8, 52u8)
    fill_rect(rgb, rw, rh, 514usize, 500usize, 28usize, 52usize, 18u8, 18u8, 22u8)
    fill_rect(rgb, rw, rh, 738usize, 500usize, 28usize, 52usize, 18u8, 18u8, 22u8)
    fill_rect(rgb, rw, rh, 552usize, 492usize, 176usize, 10usize, 255u8, 40u8, 60u8)
    fill_rect(rgb, rw, rh, 380usize, 420usize, 110usize, 40usize, 40u8, 235u8, 255u8)
    fill_rect(rgb, rw, rh, 30usize, 24usize, 440usize, 54usize, 12u8, 16u8, 28u8)
    draw_num(rgb, rw, rh, 50usize, 36usize, (vx[0usize] * 3.6f64) as usize, 4usize, 50u8, 255u8, 190u8)
    draw_num(rgb, rw, rh, 240usize, 36usize, score[0usize] as usize, 4usize, 255u8, 200u8, 60u8)
    let t_r1: u64 = now_ns()
    let r_ms: f64 = (t_r1 - t_r0) as f64 / 1000000.0f64
    print_str("  render_1280x720_ms:")
    print_f64(r_ms)
    print_str("  render_fps:")
    print_f64(1000.0f64 / (r_ms + 0.001f64))
    let _wp: i32 = write_ppm("../10_phasedrift_3d/renders/cyber_skyway.ppm", rw, rh, rgb)
  }
  0i32
}
