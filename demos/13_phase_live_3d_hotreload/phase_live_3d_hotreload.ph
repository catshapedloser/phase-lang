// Phase v2.8 Demo 13 — Live < 1 ms `.dylib` Hot-Reload inside 100% Pure-`.ph` Metal PBR 3D Drift Engine
//
// ZERO `extern "C"`, ZERO external `.metal` file, ZERO standalone C/ObjC harness!
//
// Single continuous 10-second drive (600 frames @ 60 FPS, 1280x720) hot-swapping live mid-drive:
//   - Frames   0..199: `world_v1_sunset.dylib`       (Warm Sunset Dusk Canyon + Crisp Asphalt Grip, mu=1.24)
//   - Frame       200: LIVE < 1 ms `.dylib` hot-swap V1 -> V2 (0.0 kinematic drift, 0 dropped frames)
//   - Frames 200..399: `world_v2_aurora_ice.dylib`   (Emerald/Violet Aurora Ice Sheet + Low-Friction Ice Drift, mu=0.62)
//   - Frame       400: LIVE < 1 ms `.dylib` hot-swap V2 -> V3 (0.0 kinematic drift, 0 dropped frames)
//   - Frames 400..599: `world_v3_quantum_warp.dylib` (Neon Cyan/Magenta Quantum Warp Tunnel + Boost Trails, mu=1.38)
//
// CLI Modes:
//   (default)    Runs full 600-frame live drive, writes 3 keyframes (`renders/v1_sunset.ppm`,
//                `renders/v2_aurora_ice.ppm`, `renders/v3_quantum_warp.ppm`), prints telemetry & verifies 0 leaks.
//   --stream     Pipes all 600 raw 1280x720 RGB24 frames via `write_stdout_bytes` straight into `rgb2mp4`
//                with zero stdout text pollution.
//   --multiview  Captures 4 camera angles (rear 3/4, front 3/4, side, aerial) across V1/V2/V3 for visual QA.
//   --no-ppm     Runs full 600-frame live drive & telemetry verification without writing PPM files.
soa table DriftWorld {
  px: f32,
  py: f32,
  pz: f32,
  yaw: f32,
  vx: f32,
  vy: f32,
  yr: f32,
  steer: f32,
  drift_score: f32,
  boost: f32,
  grip_mu: f32,
  world_mode: f32,
  sky_zen_r: f32,
  sky_zen_g: f32,
  sky_zen_b: f32,
  sky_hor_r: f32,
  sky_hor_g: f32,
  sky_hor_b: f32,
  road_gloss: f32,
  accent_r: f32,
  accent_g: f32,
  accent_b: f32,
  trail_glow: f32,
  warp_phase: f32,
  @cold car_id: u64,
  @cold chassis_hash: u64,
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

fn track_x(z: f64) -> f64 {
  10.5f64 * sin(z * 0.042f64) + 3.8f64 * sin(z * 0.092f64)
}

fn track_y(z: f64) -> f64 {
  2.0f64 * sin(z * 0.032f64)
}

fn checksum_kinematics(w: &DriftWorld) -> f64 {
  let mut acc: f64 = 0.0f64
  for i in 0usize..w.len {
    let wt: f64 = 1.0f64 + (i as f64 + 1.0f64) * 0.137f64
    acc = acc + wt * (w.px[i] as f64 * 1.13f64 + w.py[i] as f64 * 1.71f64 + w.pz[i] as f64 * 0.53f64 + w.yaw[i] as f64 * 2.11f64 + w.vx[i] as f64 * 0.89f64 + w.vy[i] as f64 * 1.31f64 + w.yr[i] as f64 * 2.41f64 + w.steer[i] as f64 * 1.97f64 + w.drift_score[i] as f64 * 0.07f64 + w.boost[i] as f64 * 3.17f64)
  }
  acc
}

fn checksum_cold(w: &DriftWorld) -> u64 {
  let mut acc: u64 = 14695981039346656037u64
  for i in 0usize..w.len {
    let lane: u64 = (w.car_id[i] ^ (i as u64 + 1u64) * 6364136223846793005u64) + w.chassis_hash[i] * 1315423911u64
    acc = wrapping_mul(acc ^ lane, 1099511628211u64)
  }
  acc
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

fn save_ppm(p0: str, p1: str, w: usize, h: usize, rgb: &[u8]) -> i32 {
  let r0: i32 = write_ppm(p0, w, h, rgb)
  if r0 == 0i32 {
    return 0i32
  }
  write_ppm(p1, w, h, rgb)
}

fn glyph_row_5x7(ch: u8, r: usize) -> usize {
  if ch == 65u8 {
    // A
    if r == 0usize {
      14usize
    } else if r == 3usize {
      31usize
    } else {
      17usize
    }
  } else if ch == 66u8 {
    // B
    if r == 0usize || r == 3usize || r == 6usize {
      30usize
    } else {
      17usize
    }
  } else if ch == 67u8 {
    // C
    if r == 0usize || r == 6usize {
      14usize
    } else if r == 1usize || r == 5usize {
      17usize
    } else {
      16usize
    }
  } else if ch == 68u8 {
    // D
    if r == 0usize || r == 6usize {
      30usize
    } else {
      17usize
    }
  } else if ch == 69u8 {
    // E
    if r == 0usize || r == 3usize || r == 6usize {
      31usize
    } else {
      16usize
    }
  } else if ch == 70u8 {
    // F
    if r == 0usize || r == 3usize {
      31usize
    } else {
      16usize
    }
  } else if ch == 71u8 {
    // G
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
    // H
    if r == 3usize {
      31usize
    } else {
      17usize
    }
  } else if ch == 73u8 {
    // I
    if r == 0usize || r == 6usize {
      14usize
    } else {
      4usize
    }
  } else if ch == 74u8 {
    // J
    if r == 0usize {
      15usize
    } else if r == 6usize {
      12usize
    } else if r == 5usize {
      18usize
    } else {
      2usize
    }
  } else if ch == 75u8 {
    // K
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
    // L
    if r == 6usize {
      31usize
    } else {
      16usize
    }
  } else if ch == 77u8 {
    // M
    if r == 1usize {
      27usize
    } else if r == 2usize {
      21usize
    } else {
      17usize
    }
  } else if ch == 78u8 {
    // N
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
    // O
    if r == 0usize || r == 6usize {
      14usize
    } else {
      17usize
    }
  } else if ch == 80u8 {
    // P
    if r == 0usize || r == 3usize {
      30usize
    } else if r == 1usize || r == 2usize {
      17usize
    } else {
      16usize
    }
  } else if ch == 81u8 {
    // Q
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
    // R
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
    // S
    if r == 0usize || r == 3usize || r == 6usize {
      14usize
    } else if r < 3usize {
      16usize
    } else {
      1usize
    }
  } else if ch == 84u8 {
    // T
    if r == 0usize {
      31usize
    } else {
      4usize
    }
  } else if ch == 85u8 {
    // U
    if r == 6usize {
      14usize
    } else {
      17usize
    }
  } else if ch == 86u8 {
    // V
    if r < 4usize {
      17usize
    } else if r == 4usize || r == 5usize {
      10usize
    } else {
      4usize
    }
  } else if ch == 87u8 {
    // W
    if r == 5usize {
      27usize
    } else if r == 4usize {
      21usize
    } else if r == 6usize {
      10usize
    } else {
      17usize
    }
  } else if ch == 88u8 {
    // X
    if r == 0usize || r == 1usize || r == 5usize || r == 6usize {
      17usize
    } else if r == 3usize {
      4usize
    } else {
      10usize
    }
  } else if ch == 89u8 {
    // Y
    if r == 0usize || r == 1usize {
      17usize
    } else if r == 2usize {
      10usize
    } else {
      4usize
    }
  } else if ch == 90u8 {
    // Z
    if r == 0usize || r == 6usize {
      31usize
    } else if r == 1usize {
      2usize
    } else if r == 2usize {
      4usize
    } else if r == 3usize {
      4usize
    } else if r == 4usize {
      8usize
    } else {
      16usize
    }
  } else if ch == 58u8 {
    // :
    if r == 2usize || r == 4usize {
      4usize
    } else {
      0usize
    }
  } else if ch == 46u8 {
    // .
    if r == 6usize {
      4usize
    } else {
      0usize
    }
  } else if ch == 45u8 {
    // -
    if r == 3usize {
      14usize
    } else {
      0usize
    }
  } else if ch == 43u8 {
    // +
    if r == 3usize {
      14usize
    } else if r == 2usize || r == 4usize {
      4usize
    } else {
      0usize
    }
  } else if ch == 47u8 {
    // /
    if r == 1usize {
      1usize
    } else if r == 2usize {
      2usize
    } else if r == 3usize {
      4usize
    } else if r == 4usize {
      8usize
    } else if r == 5usize {
      16usize
    } else {
      0usize
    }
  } else if ch == 62u8 {
    // >
    if r == 1usize || r == 5usize {
      16usize
    } else if r == 2usize || r == 4usize {
      8usize
    } else if r == 3usize {
      4usize
    } else {
      0usize
    }
  } else if ch == 60u8 {
    // <
    if r == 1usize || r == 5usize {
      2usize
    } else if r == 2usize || r == 4usize {
      4usize
    } else if r == 3usize {
      8usize
    } else {
      0usize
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
      if r == 1usize {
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

fn draw_char(rgb: &mut [u8], w: usize, h: usize, x0: usize, y0: usize, ch: u8, sc: usize, r: u8, g: u8, b: u8) {
  for row in 0usize..7usize {
    let bits: usize = glyph_row_5x7(ch, row)
    for col in 0usize..5usize {
      let shift: usize = 4usize - col
      if bits >> shift & 1usize != 0usize {
        for dy in 0usize..sc {
          let py: usize = y0 + row * sc + dy
          if py < h {
            for dx in 0usize..sc {
              let px: usize = x0 + col * sc + dx
              if px < w {
                let idx: usize = (py * w + px) * 3usize
                rgb[idx] = r
                rgb[idx + 1usize] = g
                rgb[idx + 2usize] = b
              }
            }
          }
        }
      }
    }
  }
}

fn draw_bytes(rgb: &mut [u8], w: usize, h: usize, x0: usize, y0: usize, text: &[u8], len: usize, sc: usize, r: u8, g: u8, b: u8) -> usize {
  for i in 0usize..len {
    draw_char(rgb, w, h, x0 + i * 6usize * sc, y0, text[i], sc, r, g, b)
  }
  x0 + len * 6usize * sc
}

fn draw_uint(rgb: &mut [u8], w: usize, h: usize, x0: usize, y0: usize, val: usize, digits_buf: &mut [u8], sc: usize, r: u8, g: u8, b: u8) -> usize {
  let mut v: usize = val
  let mut n: usize = 0usize
  if v == 0usize {
    digits_buf[0usize] = 48u8
    n = 1usize
  } else {
    while v > 0usize && n < 12usize {
      digits_buf[n] = (48usize + v % 10usize) as u8
      v = v / 10usize
      n = n + 1usize
    }
  }
  for i in 0usize..n {
    let ch: u8 = digits_buf[n - 1usize - i]
    draw_char(rgb, w, h, x0 + i * 6usize * sc, y0, ch, sc, r, g, b)
  }
  x0 + n * 6usize * sc
}

fn draw_fixed1(rgb: &mut [u8], w: usize, h: usize, x0: usize, y0: usize, val: f64, digits_buf: &mut [u8], sc: usize, r: u8, g: u8, b: u8) -> usize {
  let scaled: usize = if val > 0.0f64 {
    (val * 10.0f64 + 0.5f64) as usize
  } else {
    0usize
  }
  let whole: usize = scaled / 10usize
  let dec: usize = scaled % 10usize
  let x1: usize = draw_uint(rgb, w, h, x0, y0, whole, digits_buf, sc, r, g, b)
  draw_char(rgb, w, h, x1, y0, 46u8, sc, r, g, b)
  let x2: usize = x1 + 6usize * sc
  draw_char(rgb, w, h, x2, y0, (48usize + dec) as u8, sc, r, g, b)
  x2 + 6usize * sc
}

fn draw_fixed2(rgb: &mut [u8], w: usize, h: usize, x0: usize, y0: usize, val: f64, digits_buf: &mut [u8], sc: usize, r: u8, g: u8, b: u8) -> usize {
  let scaled: usize = if val > 0.0f64 {
    (val * 100.0f64 + 0.5f64) as usize
  } else {
    0usize
  }
  let whole: usize = scaled / 100usize
  let frac: usize = scaled % 100usize
  let d1: usize = frac / 10usize
  let d2: usize = frac % 10usize
  let x1: usize = draw_uint(rgb, w, h, x0, y0, whole, digits_buf, sc, r, g, b)
  draw_char(rgb, w, h, x1, y0, 46u8, sc, r, g, b)
  let x2: usize = x1 + 6usize * sc
  draw_char(rgb, w, h, x2, y0, (48usize + d1) as u8, sc, r, g, b)
  let x3: usize = x2 + 6usize * sc
  draw_char(rgb, w, h, x3, y0, (48usize + d2) as u8, sc, r, g, b)
  x3 + 6usize * sc
}

fn stamp_hud(rgb: &mut [u8], w: usize, h: usize, world_ver: usize, epoch: u64, swap_us: f64, kmh: f64, slip_deg: f64, grip: f64, score: f64, frame: usize, dropped: usize, lbl: &mut [u8], digits_buf: &mut [u8]) {
  // Top-Left Panel Line 1 (x=36, y=28): Active Hot-Swapped World Module Title
  if world_ver == 1usize {
    // "WORLD V1: SUNSET DUSK CANYON" (28 chars)
    lbl[0usize] = 87u8
    lbl[1usize] = 79u8
    lbl[2usize] = 82u8
    lbl[3usize] = 76u8
    lbl[4usize] = 68u8
    lbl[5usize] = 32u8
    lbl[6usize] = 86u8
    lbl[7usize] = 49u8
    lbl[8usize] = 58u8
    lbl[9usize] = 32u8
    lbl[10usize] = 83u8
    lbl[11usize] = 85u8
    lbl[12usize] = 78u8
    lbl[13usize] = 83u8
    lbl[14usize] = 69u8
    lbl[15usize] = 84u8
    lbl[16usize] = 32u8
    lbl[17usize] = 68u8
    lbl[18usize] = 85u8
    lbl[19usize] = 83u8
    lbl[20usize] = 75u8
    lbl[21usize] = 32u8
    lbl[22usize] = 67u8
    lbl[23usize] = 65u8
    lbl[24usize] = 78u8
    lbl[25usize] = 89u8
    lbl[26usize] = 79u8
    lbl[27usize] = 78u8
    let _e1: usize = draw_bytes(rgb, w, h, 36usize, 28usize, lbl, 28usize, 2usize, 255u8, 205u8, 115u8)
    // Line 2 (x=36, y=54): "DYLIB LOAD: <us> US  EP:1  ABI:OK"
    lbl[0usize] = 68u8
    lbl[1usize] = 89u8
    lbl[2usize] = 76u8
    lbl[3usize] = 73u8
    lbl[4usize] = 66u8
    lbl[5usize] = 32u8
    lbl[6usize] = 76u8
    lbl[7usize] = 79u8
    lbl[8usize] = 65u8
    lbl[9usize] = 68u8
    lbl[10usize] = 58u8
    lbl[11usize] = 32u8
    let mut cx: usize = draw_bytes(rgb, w, h, 36usize, 54usize, lbl, 12usize, 2usize, 210u8, 232u8, 250u8)
    cx = draw_fixed1(rgb, w, h, cx, 54usize, swap_us, digits_buf, 2usize, 115u8, 255u8, 195u8)
    lbl[0usize] = 32u8
    lbl[1usize] = 85u8
    lbl[2usize] = 83u8
    lbl[3usize] = 32u8
    lbl[4usize] = 32u8
    lbl[5usize] = 69u8
    lbl[6usize] = 80u8
    lbl[7usize] = 58u8
    cx = draw_bytes(rgb, w, h, cx, 54usize, lbl, 8usize, 2usize, 210u8, 232u8, 250u8)
    cx = draw_uint(rgb, w, h, cx, 54usize, epoch as usize, digits_buf, 2usize, 255u8, 235u8, 130u8)
    lbl[0usize] = 32u8
    lbl[1usize] = 32u8
    lbl[2usize] = 65u8
    lbl[3usize] = 66u8
    lbl[4usize] = 73u8
    lbl[5usize] = 58u8
    lbl[6usize] = 79u8
    lbl[7usize] = 75u8
    let _e2: usize = draw_bytes(rgb, w, h, cx, 54usize, lbl, 8usize, 2usize, 130u8, 255u8, 185u8)
  } else if world_ver == 2usize {
    // "WORLD V2: AURORA ICE SHEET" (26 chars)
    lbl[0usize] = 87u8
    lbl[1usize] = 79u8
    lbl[2usize] = 82u8
    lbl[3usize] = 76u8
    lbl[4usize] = 68u8
    lbl[5usize] = 32u8
    lbl[6usize] = 86u8
    lbl[7usize] = 50u8
    lbl[8usize] = 58u8
    lbl[9usize] = 32u8
    lbl[10usize] = 65u8
    lbl[11usize] = 85u8
    lbl[12usize] = 82u8
    lbl[13usize] = 79u8
    lbl[14usize] = 82u8
    lbl[15usize] = 65u8
    lbl[16usize] = 32u8
    lbl[17usize] = 73u8
    lbl[18usize] = 67u8
    lbl[19usize] = 69u8
    lbl[20usize] = 32u8
    lbl[21usize] = 83u8
    lbl[22usize] = 72u8
    lbl[23usize] = 69u8
    lbl[24usize] = 69u8
    lbl[25usize] = 84u8
    let _e1: usize = draw_bytes(rgb, w, h, 36usize, 28usize, lbl, 26usize, 2usize, 105u8, 255u8, 215u8)
    // Line 2 (x=36, y=54): "SWAP V1>V2: <us> US  EP:2  0DRIFT"
    lbl[0usize] = 83u8
    lbl[1usize] = 87u8
    lbl[2usize] = 65u8
    lbl[3usize] = 80u8
    lbl[4usize] = 32u8
    lbl[5usize] = 86u8
    lbl[6usize] = 49u8
    lbl[7usize] = 62u8
    lbl[8usize] = 86u8
    lbl[9usize] = 50u8
    lbl[10usize] = 58u8
    lbl[11usize] = 32u8
    let mut cx: usize = draw_bytes(rgb, w, h, 36usize, 54usize, lbl, 12usize, 2usize, 210u8, 240u8, 255u8)
    cx = draw_fixed1(rgb, w, h, cx, 54usize, swap_us, digits_buf, 2usize, 115u8, 255u8, 175u8)
    lbl[0usize] = 32u8
    lbl[1usize] = 85u8
    lbl[2usize] = 83u8
    lbl[3usize] = 32u8
    lbl[4usize] = 32u8
    lbl[5usize] = 69u8
    lbl[6usize] = 80u8
    lbl[7usize] = 58u8
    cx = draw_bytes(rgb, w, h, cx, 54usize, lbl, 8usize, 2usize, 210u8, 240u8, 255u8)
    cx = draw_uint(rgb, w, h, cx, 54usize, epoch as usize, digits_buf, 2usize, 255u8, 235u8, 130u8)
    lbl[0usize] = 32u8
    lbl[1usize] = 32u8
    lbl[2usize] = 48u8
    lbl[3usize] = 68u8
    lbl[4usize] = 82u8
    lbl[5usize] = 73u8
    lbl[6usize] = 70u8
    lbl[7usize] = 84u8
    let _e2: usize = draw_bytes(rgb, w, h, cx, 54usize, lbl, 8usize, 2usize, 125u8, 255u8, 200u8)
  } else {
    // "WORLD V3: QUANTUM WARP TUNNEL" (29 chars)
    lbl[0usize] = 87u8
    lbl[1usize] = 79u8
    lbl[2usize] = 82u8
    lbl[3usize] = 76u8
    lbl[4usize] = 68u8
    lbl[5usize] = 32u8
    lbl[6usize] = 86u8
    lbl[7usize] = 51u8
    lbl[8usize] = 58u8
    lbl[9usize] = 32u8
    lbl[10usize] = 81u8
    lbl[11usize] = 85u8
    lbl[12usize] = 65u8
    lbl[13usize] = 78u8
    lbl[14usize] = 84u8
    lbl[15usize] = 85u8
    lbl[16usize] = 77u8
    lbl[17usize] = 32u8
    lbl[18usize] = 87u8
    lbl[19usize] = 65u8
    lbl[20usize] = 82u8
    lbl[21usize] = 80u8
    lbl[22usize] = 32u8
    lbl[23usize] = 84u8
    lbl[24usize] = 85u8
    lbl[25usize] = 78u8
    lbl[26usize] = 78u8
    lbl[27usize] = 69u8
    lbl[28usize] = 76u8
    let _e1: usize = draw_bytes(rgb, w, h, 36usize, 28usize, lbl, 29usize, 2usize, 255u8, 125u8, 255u8)
    // Line 2 (x=36, y=54): "SWAP V2>V3: <us> US  EP:3  0DRIFT"
    lbl[0usize] = 83u8
    lbl[1usize] = 87u8
    lbl[2usize] = 65u8
    lbl[3usize] = 80u8
    lbl[4usize] = 32u8
    lbl[5usize] = 86u8
    lbl[6usize] = 50u8
    lbl[7usize] = 62u8
    lbl[8usize] = 86u8
    lbl[9usize] = 51u8
    lbl[10usize] = 58u8
    lbl[11usize] = 32u8
    let mut cx: usize = draw_bytes(rgb, w, h, 36usize, 54usize, lbl, 12usize, 2usize, 210u8, 240u8, 255u8)
    cx = draw_fixed1(rgb, w, h, cx, 54usize, swap_us, digits_buf, 2usize, 105u8, 255u8, 255u8)
    lbl[0usize] = 32u8
    lbl[1usize] = 85u8
    lbl[2usize] = 83u8
    lbl[3usize] = 32u8
    lbl[4usize] = 32u8
    lbl[5usize] = 69u8
    lbl[6usize] = 80u8
    lbl[7usize] = 58u8
    cx = draw_bytes(rgb, w, h, cx, 54usize, lbl, 8usize, 2usize, 210u8, 240u8, 255u8)
    cx = draw_uint(rgb, w, h, cx, 54usize, epoch as usize, digits_buf, 2usize, 255u8, 235u8, 130u8)
    lbl[0usize] = 32u8
    lbl[1usize] = 32u8
    lbl[2usize] = 48u8
    lbl[3usize] = 68u8
    lbl[4usize] = 82u8
    lbl[5usize] = 73u8
    lbl[6usize] = 70u8
    lbl[7usize] = 84u8
    let _e2: usize = draw_bytes(rgb, w, h, cx, 54usize, lbl, 8usize, 2usize, 125u8, 255u8, 255u8)
  }
  // Top-Right Panel Line 1 (x=836, y=28): "KMH:<nnn>  SLIP:<nn> DEG"
  lbl[0usize] = 75u8
  lbl[1usize] = 77u8
  lbl[2usize] = 72u8
  lbl[3usize] = 58u8
  let mut rx: usize = draw_bytes(rgb, w, h, 836usize, 28usize, lbl, 4usize, 2usize, 200u8, 232u8, 255u8)
  rx = draw_uint(rgb, w, h, rx + 4usize, 28usize, (kmh + 0.5f64) as usize, digits_buf, 2usize, 255u8, 238u8, 120u8)
  lbl[0usize] = 32u8
  lbl[1usize] = 32u8
  lbl[2usize] = 83u8
  lbl[3usize] = 76u8
  lbl[4usize] = 73u8
  lbl[5usize] = 80u8
  lbl[6usize] = 58u8
  rx = draw_bytes(rgb, w, h, 960usize, 28usize, lbl, 7usize, 2usize, 200u8, 232u8, 255u8)
  rx = draw_uint(rgb, w, h, rx + 4usize, 28usize, (slip_deg + 0.5f64) as usize, digits_buf, 2usize, 110u8, 255u8, 215u8)
  lbl[0usize] = 32u8
  lbl[1usize] = 68u8
  lbl[2usize] = 69u8
  lbl[3usize] = 71u8
  let _r1: usize = draw_bytes(rgb, w, h, rx, 28usize, lbl, 4usize, 2usize, 180u8, 220u8, 240u8)
  // Top-Right Panel Line 2 (x=836, y=54): "GRIP:<x.xx>  PTS:<nnnnn>"
  lbl[0usize] = 71u8
  lbl[1usize] = 82u8
  lbl[2usize] = 73u8
  lbl[3usize] = 80u8
  lbl[4usize] = 58u8
  let gx1: usize = draw_bytes(rgb, w, h, 836usize, 54usize, lbl, 5usize, 2usize, 200u8, 232u8, 255u8)
  let _gx2: usize = draw_fixed2(rgb, w, h, gx1 + 4usize, 54usize, grip, digits_buf, 2usize, 255u8, 195u8, 105u8)
  lbl[0usize] = 80u8
  lbl[1usize] = 84u8
  lbl[2usize] = 83u8
  lbl[3usize] = 58u8
  let px1: usize = draw_bytes(rgb, w, h, 984usize, 54usize, lbl, 4usize, 2usize, 200u8, 232u8, 255u8)
  let _px2: usize = draw_uint(rgb, w, h, px1 + 4usize, 54usize, (score + 0.5f64) as usize, digits_buf, 2usize, 130u8, 255u8, 185u8)
  // Top-Right Panel Line 3 (x=836, y=80): "F:<nnn>/600  60FPS  <d>DROP"
  lbl[0usize] = 70u8
  lbl[1usize] = 58u8
  let mut fx: usize = draw_bytes(rgb, w, h, 836usize, 80usize, lbl, 2usize, 2usize, 170u8, 210u8, 240u8)
  fx = draw_uint(rgb, w, h, fx, 80usize, frame + 1usize, digits_buf, 2usize, 245u8, 248u8, 255u8)
  lbl[0usize] = 47u8
  lbl[1usize] = 54u8
  lbl[2usize] = 48u8
  lbl[3usize] = 48u8
  lbl[4usize] = 32u8
  lbl[5usize] = 32u8
  lbl[6usize] = 54u8
  lbl[7usize] = 48u8
  lbl[8usize] = 70u8
  lbl[9usize] = 80u8
  lbl[10usize] = 83u8
  lbl[11usize] = 32u8
  lbl[12usize] = 32u8
  fx = draw_bytes(rgb, w, h, fx, 80usize, lbl, 13usize, 2usize, 135u8, 240u8, 225u8)
  fx = draw_uint(rgb, w, h, fx, 80usize, dropped, digits_buf, 2usize, 120u8, 255u8, 175u8)
  lbl[0usize] = 68u8
  lbl[1usize] = 82u8
  lbl[2usize] = 79u8
  lbl[3usize] = 80u8
  let _f2: usize = draw_bytes(rgb, w, h, fx, 80usize, lbl, 4usize, 2usize, 120u8, 255u8, 175u8)
}

fn fill_uniforms(u: &mut [f32], w: &DriftWorld, t_sec: f64, frame: usize, cam_x: f64, cam_y: f64, cam_z: f64, cam_yaw: f64, cam_pitch: f64, cam_roll: f64, swap_flash: f64, show_hud: f64, focal: f64) {
  let hx: f64 = w.px[0usize] as f64
  let hy: f64 = w.py[0usize] as f64
  let hz: f64 = w.pz[0usize] as f64
  let hyaw: f64 = -(w.yaw[0usize] as f64)
  let hsteer: f64 = -(w.steer[0usize] as f64)
  let hslip: f64 = abs(atan2(w.vy[0usize] as f64, w.vx[0usize] as f64))
  // Quantum Ghost Twin: superposed optimal racing line cleanly offset in opposite lane
  let gz: f64 = hz + 7.4f64 + 1.4f64 * sin(t_sec * 0.85f64)
  let gx: f64 = track_x(gz) + 2.25f64 + 0.45f64 * cos(t_sec * 0.72f64)
  let gy: f64 = track_y(gz)
  let gyaw: f64 = -atan2(track_x(gz + 1.5f64) - track_x(gz), 1.5f64) + 0.16f64
  u[0usize] = t_sec as f32
  u[1usize] = w.world_mode[0usize]
  u[2usize] = cam_x as f32
  u[3usize] = cam_y as f32
  u[4usize] = cam_z as f32
  u[5usize] = cam_yaw as f32
  u[6usize] = cam_roll as f32
  u[7usize] = hx as f32
  u[8usize] = hy as f32
  u[9usize] = hz as f32
  u[10usize] = hyaw as f32
  u[11usize] = hsteer as f32
  u[12usize] = gx as f32
  u[13usize] = gy as f32
  u[14usize] = gz as f32
  u[15usize] = gyaw as f32
  u[16usize] = w.px[1usize]
  u[17usize] = w.py[1usize]
  u[18usize] = w.pz[1usize]
  u[19usize] = -w.yaw[1usize]
  u[20usize] = w.px[2usize]
  u[21usize] = w.py[2usize]
  u[22usize] = w.pz[2usize]
  u[23usize] = -w.yaw[2usize]
  u[24usize] = w.px[3usize]
  u[25usize] = w.py[3usize]
  u[26usize] = w.pz[3usize]
  u[27usize] = -w.yaw[3usize]
  u[28usize] = w.sky_zen_r[0usize]
  u[29usize] = w.sky_zen_g[0usize]
  u[30usize] = w.sky_zen_b[0usize]
  u[31usize] = w.sky_hor_r[0usize]
  u[32usize] = w.sky_hor_g[0usize]
  u[33usize] = w.sky_hor_b[0usize]
  u[34usize] = w.road_gloss[0usize]
  u[35usize] = w.accent_r[0usize]
  u[36usize] = w.accent_g[0usize]
  u[37usize] = w.accent_b[0usize]
  u[38usize] = w.trail_glow[0usize]
  u[39usize] = w.warp_phase[0usize]
  u[40usize] = w.boost[0usize]
  u[41usize] = w.grip_mu[0usize]
  u[42usize] = (frame as f64 + 1.0f64) as f32 / 600.0f32
  u[43usize] = swap_flash as f32
  u[44usize] = cam_pitch as f32
  u[45usize] = show_hud as f32
  u[46usize] = hslip as f32
  u[47usize] = focal as f32
}

fn open_v1_plugin(w: &DriftWorld) -> i64 {
  let mut hr: i64 = hot_reload_open("world_v1_sunset.dylib", w)
  if hr < 1i64 {
    hr = hot_reload_open("demos/13_phase_live_3d_hotreload/world_v1_sunset.dylib", w)
  }
  hr
}

fn swap_v2_plugin(hr: i64) -> i32 {
  let mut rc: i32 = hot_reload_swap(hr, "world_v2_aurora_ice.dylib")
  if rc < 0i32 {
    rc = hot_reload_swap(hr, "demos/13_phase_live_3d_hotreload/world_v2_aurora_ice.dylib")
  }
  rc
}

fn swap_v3_plugin(hr: i64) -> i32 {
  let mut rc: i32 = hot_reload_swap(hr, "world_v3_quantum_warp.dylib")
  if rc < 0i32 {
    rc = hot_reload_swap(hr, "demos/13_phase_live_3d_hotreload/world_v3_quantum_warp.dylib")
  }
  rc
}

pub fn main() -> i32 {
  // Parse optional CLI flags via native `cli_arg_count` / `cli_arg_bytes`
  let mut mode_stream: bool = false
  let mut mode_multiview: bool = false
  let mut mode_no_ppm: bool = false
  let argc: i64 = cli_arg_count()
  region argbuf {
    let mut ab = alloc<u8>(64usize) in argbuf
    if argc > 1i64 {
      for ai in 1usize..argc as usize {
        let n: i64 = cli_arg_bytes(ai, ab)
        if n == 8i64 && ab[0usize] == 45u8 && ab[1usize] == 45u8 && ab[2usize] == 115u8 && ab[3usize] == 116u8 {
          mode_stream = true
        } else if n == 11i64 && ab[0usize] == 45u8 && ab[1usize] == 45u8 && ab[2usize] == 109u8 && ab[3usize] == 117u8 {
          mode_multiview = true
        } else if n == 8i64 && ab[0usize] == 45u8 && ab[1usize] == 45u8 && ab[2usize] == 110u8 && ab[3usize] == 111u8 {
          mode_no_ppm = true
        }
      }
    }
  }
  if !mode_stream {
    print_str("=== Phase v2.8 Demo 13: Live <1ms .dylib Hot-Reload Metal PBR 3D Drift Engine ===")
  }
  // 100% embedded Metal PBR compute kernel driven live by hot-swapped `DriftWorld` SoA columns
  let msl: str = "#include <metal_stdlib>\nusing namespace metal;\nstatic inline float smin(float a, float b, float k) {\n  float h = clamp(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);\n  return mix(b, a, h) - k * h * (1.0f - h);\n}\nstatic inline float sdBox(float3 p, float3 b) {\n  float3 q = abs(p) - b;\n  return length(max(q, 0.0f)) + min(max(q.x, max(q.y, q.z)), 0.0f);\n}\nstatic inline float sdRoundBox(float3 p, float3 b, float r) {\n  float3 q = abs(p) - b;\n  return length(max(q, 0.0f)) + min(max(q.x, max(q.y, q.z)), 0.0f) - r;\n}\nstatic inline float sdCylinderX(float3 p, float r, float h) {\n  float2 d = abs(float2(length(p.yz), p.x)) - float2(r, h);\n  return min(max(d.x, d.y), 0.0f) + length(max(d, 0.0f));\n}\nstatic inline float2 rot2(float2 p, float a) {\n  float c = cos(a), s = sin(a);\n  return float2(c * p.x - s * p.y, s * p.x + c * p.y);\n}\nstatic inline float trackX(float z) {\n  return 10.5f * sin(z * 0.042f) + 3.8f * sin(z * 0.092f);\n}\nstatic inline float trackY(float z) {\n  return 2.0f * sin(z * 0.032f);\n}\nstatic inline float hash12(float2 p) {\n  float3 p3 = fract(float3(p.xyx) * 0.1031f);\n  p3 += dot(p3, p3.yzx + 33.33f);\n  return fract((p3.x + p3.y) * p3.z);\n}\nstatic inline float noise2(float2 p) {\n  float2 i = floor(p);\n  float2 f = fract(p);\n  f = f * f * (3.0f - 2.0f * f);\n  return mix(mix(hash12(i), hash12(i + float2(1.0f, 0.0f)), f.x),\n             mix(hash12(i + float2(0.0f, 1.0f)), hash12(i + float2(1.0f, 1.0f)), f.x), f.y);\n}\nstatic inline float fbmRidged(float2 p) {\n  float v = 0.0f, a = 0.55f;\n  for (int i = 0; i < 4; ++i) {\n    float n = 1.0f - abs(noise2(p) * 2.0f - 1.0f);\n    v += a * n * n;\n    p = p * 2.15f + float2(13.7f, 7.3f);\n    a *= 0.48f;\n  }\n  return v;\n}\nstruct CarHit { float d; int mat; };\nstatic inline CarHit mapCar(float3 wp, float3 cpos, float yaw, float steer, float t_sec, float boost) {\n  float3 q = wp - cpos;\n  float bnd = length(q - float3(0.0f, 0.55f, 0.0f)) - 3.15f;\n  if (bnd > 0.6f) return { bnd, 0 };\n  q.xz = rot2(q.xz, -yaw);\n  float3 p_body = q - float3(0.0f, 0.43f, 0.0f);\n  float nose_taper = mix(0.94f, 1.03f, smoothstep(2.0f, -1.5f, p_body.z));\n  float hood_drop = smoothstep(0.45f, 2.25f, p_body.z) * 0.14f;\n  float3 b_ext = float3(0.96f * nose_taper, 0.23f - hood_drop * 0.35f, 2.16f);\n  float d_body = sdRoundBox(p_body + float3(0.0f, hood_drop * 0.45f, 0.0f), b_ext, 0.045f);\n  float3 p_ar = float3(abs(q.x) - 0.96f, q.y - 0.39f, q.z + 1.32f);\n  float3 p_af = float3(abs(q.x) - 0.94f, q.y - 0.38f, q.z - 1.34f);\n  float d_arch = min(sdRoundBox(p_ar, float3(0.16f, 0.21f, 0.50f), 0.04f),\n                     sdRoundBox(p_af, float3(0.15f, 0.20f, 0.46f), 0.04f));\n  d_body = smin(d_body, d_arch, 0.06f);\n  float d_well_r = sdCylinderX(float3(abs(q.x) - 1.02f, q.y - 0.33f, q.z + 1.32f), 0.40f, 0.24f);\n  float d_well_f = sdCylinderX(float3(abs(q.x) - 1.01f, q.y - 0.33f, q.z - 1.34f), 0.39f, 0.24f);\n  d_body = max(d_body, -min(d_well_r, d_well_f));\n  float3 p_cab = q - float3(0.0f, 0.84f, -0.22f);\n  float cab_taper = mix(0.84f, 0.65f, clamp((p_cab.y + 0.1f) * 2.5f, 0.0f, 1.0f));\n  float fastback = smoothstep(-0.2f, -1.55f, p_cab.z) * 0.20f;\n  float d_cab = sdRoundBox(float3(p_cab.x / cab_taper, p_cab.y + fastback, p_cab.z),\n                           float3(0.75f, 0.19f, 1.05f), 0.045f);\n  float d_shell = smin(d_body, d_cab, 0.03f);\n  float d_trim = sdRoundBox(q - float3(0.0f, 0.14f, 0.02f), float3(1.06f, 0.035f, 2.23f), 0.015f);\n  float d_diff = sdBox(q - float3(0.0f, 0.24f, -2.18f), float3(0.72f, 0.10f, 0.08f));\n  float d_wing_b = sdRoundBox(q - float3(0.0f, 1.15f, -1.96f), float3(1.10f, 0.022f, 0.18f), 0.01f);\n  float d_wing_u = sdBox(float3(abs(q.x) - 0.46f, q.y - 0.88f, q.z + 1.90f), float3(0.025f, 0.27f, 0.09f));\n  d_trim = min(min(d_trim, d_diff), min(d_wing_b, d_wing_u));\n  float d_oled = sdRoundBox(float3(abs(q.x) - 0.56f, q.y - 0.53f, q.z + 2.21f), float3(0.28f, 0.028f, 0.025f), 0.008f);\n  float d_cbar = sdRoundBox(q - float3(0.0f, 0.53f, -2.21f), float3(0.84f, 0.012f, 0.02f), 0.005f);\n  d_oled = min(d_oled, d_cbar);\n  float d_head = sdRoundBox(float3(abs(q.x) - 0.62f, q.y - 0.43f, q.z - 2.19f), float3(0.24f, 0.025f, 0.025f), 0.008f);\n  float3 pw_r = float3(abs(q.x) - 0.99f, q.y - 0.33f, q.z + 1.32f);\n  pw_r.xy = rot2(pw_r.xy, -0.09f);\n  float d_wr = sdCylinderX(pw_r, 0.33f, 0.16f);\n  float d_rim_r = sdCylinderX(pw_r, 0.21f, 0.168f);\n  float d_cal_r = sdCylinderX(pw_r, 0.13f, 0.175f);\n  float3 pw_f = float3(abs(q.x) - 0.98f, q.y - 0.32f, q.z - 1.34f);\n  float sx = q.x >= 0.0f ? 1.0f : -1.0f;\n  pw_f.xz = rot2(pw_f.xz, -steer * sx);\n  pw_f.xy = rot2(pw_f.xy, -0.08f);\n  float d_wf = sdCylinderX(pw_f, 0.32f, 0.15f);\n  float d_rim_f = sdCylinderX(pw_f, 0.20f, 0.158f);\n  float d_cal_f = sdCylinderX(pw_f, 0.12f, 0.165f);\n  float d_tire = min(d_wr, d_wf);\n  float d_rim = min(d_rim_r, d_rim_f);\n  float d_cal = min(d_cal_r, d_cal_f);\n  float fl = 0.28f + 0.55f * boost + 0.12f * sin(t_sec * 42.0f);\n  float3 p_fl = float3(abs(q.x) - 0.44f, q.y - 0.21f, q.z + 2.28f + fl * 0.5f);\n  float d_flame = sdRoundBox(p_fl, float3(0.052f, 0.044f, fl * 0.5f), 0.03f);\n  CarHit res = { d_shell, (q.y > 0.64f && q.z > -1.45f && q.z < 0.92f) ? 2 : 1 };\n  if (d_trim < res.d)  { res.d = d_trim; res.mat = 3; }\n  if (d_tire < res.d)  { res.d = d_tire; res.mat = 4; }\n  if (d_rim < res.d)   { res.d = d_rim;  res.mat = 5; }\n  if (d_cal < res.d)   { res.d = d_cal;  res.mat = 6; }\n  if (d_oled < res.d)  { res.d = d_oled; res.mat = 7; }\n  if (d_flame < res.d) { res.d = d_flame; res.mat = 8; }\n  if (d_head < res.d)  { res.d = d_head; res.mat = 9; }\n  return res;\n}\nstruct WorldHit { float d; int mat; };\nstatic inline WorldHit mapWorld(float3 p, constant float* u) {\n  float t_sec = u[0];\n  uint wmode = (uint)(u[1] + 0.5f);\n  float boost = u[40];\n  float tx = trackX(p.z);\n  float ty = trackY(p.z);\n  float dx = p.x - tx;\n  float dy = p.y - ty;\n  float road_w = 6.6f;\n  float d_road = max(abs(dx) - road_w, max(dy, -dy - 0.8f));\n  float d_rail_l = sdBox(float3(dx + road_w, dy - 0.40f, 0.0f), float3(0.16f, 0.40f, 1e4f));\n  float d_rail_r = sdBox(float3(dx - road_w, dy - 0.40f, 0.0f), float3(0.16f, 0.40f, 1e4f));\n  float d_env = 1e4f;\n  int env_mat = 13;\n  if (wmode == 0u) {\n    // V1: Red-orange sandstone canyon walls (high left canyon ridge + lower right mesa)\n    float ridge_l = fbmRidged(float2(p.z * 0.042f, p.y * 0.095f)) * 7.2f;\n    float cliff_l = max((road_w + 4.8f + ridge_l) + dx, p.y - (ty + 17.5f + ridge_l * 1.15f));\n    float ridge_r = fbmRidged(float2(p.z * 0.036f + 7.1f, p.y * 0.11f)) * 5.2f;\n    float cliff_r = max((road_w + 11.5f + ridge_r) - dx, p.y - (ty + 8.5f + ridge_r * 0.85f));\n    d_env = min(cliff_l, cliff_r);\n    env_mat = 13;\n  } else if (wmode == 1u) {\n    // V2: Crystalline glacier ice ridges flanking the frozen ice sheet\n    float ice_l = fbmRidged(float2(p.z * 0.055f, p.y * 0.12f)) * 6.4f;\n    float ice_r = fbmRidged(float2(p.z * 0.052f + 19.3f, p.y * 0.12f)) * 6.0f;\n    float wall_l = max((road_w + 5.8f + ice_l) + dx, p.y - (ty + 13.0f + ice_l * 1.1f));\n    float wall_r = max((road_w + 7.5f + ice_r) - dx, p.y - (ty + 10.5f + ice_r * 0.9f));\n    d_env = min(wall_l, wall_r);\n    env_mat = 15;\n  } else {\n    // V3: Quantum Warp Tunnel — luminous arched neon warp ribs every 14m\n    float tz = fmod(p.z + 7.0f, 14.0f) - 7.0f;\n    float2 arch_p = float2(dx, dy - 1.2f);\n    float ring_r = abs(length(arch_p) - 7.85f) - 0.22f;\n    float d_ring = max(max(ring_r, abs(tz) - 0.34f), -dy);\n    float d_shell = max(abs(length(arch_p) - 9.4f) - 0.25f, -(dy + 0.1f));\n    // Keep top slit partially open so cosmic warp sky gleams through\n    float slit = abs(dx) - 3.0f;\n    d_shell = max(d_shell, -max(dy - 7.0f, -slit));\n    d_env = min(d_ring, d_shell);\n    env_mat = (d_ring < d_shell) ? 16 : 17;\n  }\n  float d_gantry = 1e4f;\n  if (wmode != 2u) {\n    float gz = fmod(p.z + 17.0f, 34.0f) - 17.0f;\n    float d_gan_l = sdBox(float3(dx + road_w + 0.1f, dy - 2.9f, gz), float3(0.20f, 2.9f, 0.20f));\n    float d_gan_r = sdBox(float3(dx - road_w - 0.1f, dy - 2.9f, gz), float3(0.20f, 2.9f, 0.20f));\n    float d_gan_t = sdBox(float3(dx, dy - 5.8f, gz), float3(road_w + 0.3f, 0.20f, 0.24f));\n    d_gantry = min(d_gan_t, min(d_gan_l, d_gan_r));\n  }\n  WorldHit hit = { d_road, 10 };\n  if (d_rail_l < hit.d) { hit.d = d_rail_l; hit.mat = 11; }\n  if (d_rail_r < hit.d) { hit.d = d_rail_r; hit.mat = 12; }\n  if (d_env    < hit.d) { hit.d = d_env;    hit.mat = env_mat; }\n  if (d_gantry < hit.d) { hit.d = d_gantry; hit.mat = 14; }\n  CarHit ch  = mapCar(p, float3(u[7],  u[8],  u[9]),  u[10], u[11], t_sec, boost);\n  if (ch.d  < hit.d) { hit.d = ch.d;  hit.mat = ch.mat; }\n  CarHit cr1 = mapCar(p, float3(u[16], u[17], u[18]), u[19], -0.22f, t_sec, boost * 0.7f);\n  if (cr1.d < hit.d) { hit.d = cr1.d; hit.mat = cr1.mat + 30; }\n  CarHit cr2 = mapCar(p, float3(u[20], u[21], u[22]), u[23],  0.18f, t_sec, boost * 0.7f);\n  if (cr2.d < hit.d) { hit.d = cr2.d; hit.mat = cr2.mat + 40; }\n  CarHit cr3 = mapCar(p, float3(u[24], u[25], u[26]), u[27], -0.15f, t_sec, boost * 0.7f);\n  if (cr3.d < hit.d) { hit.d = cr3.d; hit.mat = cr3.mat + 50; }\n  CarHit cg  = mapCar(p, float3(u[12], u[13], u[14]), u[15], u[11], t_sec, boost);\n  if (cg.d  < hit.d) { hit.d = cg.d;  hit.mat = cg.mat + 20; }\n  return hit;\n}\nstatic inline float3 calcNormal(float3 p, constant float* u) {\n  float2 e = float2(0.012f, 0.0f);\n  float d = mapWorld(p, u).d;\n  return normalize(float3(\n    d - mapWorld(p - e.xyy, u).d,\n    d - mapWorld(p - e.yxy, u).d,\n    d - mapWorld(p - e.yyx, u).d\n  ));\n}\nstatic inline float3 skyGradient(float3 rd, constant float* u, bool with_stars) {\n  uint wmode = (uint)(u[1] + 0.5f);\n  float t_sec = u[0];\n  float warp_ph = u[39];\n  float3 zenith = float3(u[28], u[29], u[30]);\n  float3 horiz  = float3(u[31], u[32], u[33]);\n  float3 mid    = mix(horiz, zenith, 0.58f) + float3(u[35], u[36], u[37]) * 0.04f;\n  float h = clamp(rd.y * 1.65f + 0.05f, 0.0f, 1.0f);\n  float3 col = h < 0.34f ? mix(horiz, mid, h / 0.34f) : mix(mid, zenith, pow((h - 0.34f) / 0.66f, 0.75f));\n  if (with_stars && rd.y > 0.10f) {\n    float2 suv = floor(rd.xy * 260.0f);\n    if (hash12(suv) > 0.993f) col += float3(0.75f, 0.85f, 1.0f) * smoothstep(0.10f, 0.38f, rd.y);\n  }\n  if (wmode == 0u) {\n    // V1 Sunset Canyon blazing dusk sun + warm crimson atmospheric scatter\n    float3 sdir = normalize(float3(0.32f, 0.12f, 0.94f));\n    float sd = max(dot(rd, sdir), 0.0f);\n    col += float3(1.0f, 0.32f, 0.08f) * pow(sd, 22.0f) * 0.95f;\n    col += float3(1.0f, 0.78f, 0.38f) * smoothstep(0.9960f, 0.9988f, sd) * 1.55f;\n  } else if (wmode == 1u) {\n    // V2 Aurora Ice Sheet: vivid emerald + electric-violet Borealis curtains over midnight sky\n    if (rd.y > 0.01f) {\n      float wave1 = sin(rd.x * 6.5f + t_sec * 0.65f + noise2(rd.xy * 3.6f + t_sec * 0.15f) * 3.2f);\n      float wave2 = sin(rd.x * 9.8f - t_sec * 0.85f + noise2(rd.xy * 4.8f) * 2.5f);\n      float band1 = exp(-abs(wave1) * 2.4f) * smoothstep(0.01f, 0.20f, rd.y) * smoothstep(0.68f, 0.18f, rd.y);\n      float band2 = exp(-abs(wave2) * 2.8f) * smoothstep(0.05f, 0.28f, rd.y) * smoothstep(0.76f, 0.24f, rd.y);\n      col += float3(0.06f, 1.00f, 0.56f) * band1 * 1.25f;\n      col += float3(0.62f, 0.18f, 1.00f) * band2 * 1.10f;\n    }\n  } else {\n    // V3 Quantum Warp Tunnel: cosmic obsidian void with neon cyan/magenta warp star-streaks\n    float ang = atan2(rd.y, rd.x);\n    float rad = length(rd.xy);\n    float streak = pow(max(0.0f, sin(ang * 24.0f + warp_ph * 1.8f) * sin(rad * 18.0f - warp_ph * 4.5f)), 5.0f);\n    col += mix(float3(0.05f, 0.95f, 1.0f), float3(1.0f, 0.12f, 0.82f), 0.5f + 0.5f * sin(ang * 4.0f + warp_ph)) * streak * 0.65f;\n  }\n  return col;\n}\nstatic inline float3 acesFilm(float3 x) {\n  return clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f);\n}\nkernel void phase_live_3d_hotreload_kernel(\n  device uchar* out_rgb [[buffer(0)]],\n  constant float* u [[buffer(1)]],\n  constant uint2* dims [[buffer(2)]],\n  uint2 gid [[thread_position_in_grid]]\n) {\n  uint w = dims->x;\n  uint h = dims->y;\n  if (gid.x >= w || gid.y >= h) return;\n  float t_sec = u[0];\n  uint wmode = (uint)(u[1] + 0.5f);\n  float3 accent = float3(u[35], u[36], u[37]);\n  float road_gloss = u[34];\n  float trail_glow = u[38];\n  float warp_ph = u[39];\n  float boost = u[40];\n  float cam_pitch = u[44];\n  float hero_slip = u[46];\n  float focal = u[47];\n  float2 res = float2(float(w), float(h));\n  float2 uv = (float2(float(gid.x), float(h - 1u - gid.y)) - 0.5f * res) / res.y;\n  float3 ro = float3(u[2], u[3], u[4]);\n  float3 rd = normalize(float3(uv.x, uv.y, focal));\n  rd.xy = rot2(rd.xy, u[6]);\n  rd.yz = rot2(rd.yz, -cam_pitch);\n  rd.xz = rot2(rd.xz, u[5]);\n  float t = 0.0f;\n  WorldHit hit = { 1e5f, 0 };\n  for (int i = 0; i < 72; ++i) {\n    float3 p = ro + rd * t;\n    hit = mapWorld(p, u);\n    if (hit.d < 0.012f || t > 108.0f) break;\n    t += hit.d * 0.86f;\n  }\n  float3 sky = skyGradient(rd, u, true);\n  float3 col = sky;\n  if (t < 108.0f) {\n    float3 p = ro + rd * t;\n    float3 n = calcNormal(p, u);\n    float3 sun_dir = wmode == 0u ? normalize(float3(0.32f, 0.28f, 0.90f)) : normalize(float3(0.25f, 0.55f, 0.78f));\n    float3 half_v = normalize(sun_dir - rd);\n    float ndl = max(dot(n, sun_dir), 0.0f);\n    float fres = pow(1.0f - max(dot(n, -rd), 0.0f), 4.0f);\n    float ao = 1.0f;\n    if (hit.mat == 10) {\n      ao *= smoothstep(0.85f, 2.35f, length(p.xz - float2(u[7],  u[9])));\n      ao *= smoothstep(0.85f, 2.25f, length(p.xz - float2(u[16], u[18])));\n      ao *= smoothstep(0.85f, 2.25f, length(p.xz - float2(u[20], u[22])));\n      ao *= smoothstep(0.85f, 2.25f, length(p.xz - float2(u[24], u[26])));\n      ao = mix(0.18f, 1.0f, ao);\n    }\n    int bm = hit.mat >= 50 ? hit.mat - 50 : (hit.mat >= 40 ? hit.mat - 40 : (hit.mat >= 30 ? hit.mat - 30 : (hit.mat >= 20 ? hit.mat - 20 : hit.mat)));\n    bool is_ghost = (hit.mat >= 20 && hit.mat < 30);\n    bool is_r1 = (hit.mat >= 30 && hit.mat < 40);\n    bool is_r2 = (hit.mat >= 40 && hit.mat < 50);\n    bool is_r3 = (hit.mat >= 50);\n    if (bm == 10) {\n      // Road surface dynamically transformed by live hot-swapped world plugin!\n      float rip_s = wmode == 1u ? 0.010f : 0.026f;\n      float rip = noise2(p.xz * 3.2f) * rip_s;\n      float3 nr = normalize(n + float3(rip, 0.0f, rip));\n      float3 refl_col = skyGradient(reflect(rd, nr), u, false) * (0.28f + 0.52f * road_gloss);\n      float dx = p.x - trackX(p.z);\n      float tail_ref = exp(-abs(p.x - u[7]) * 1.35f) * smoothstep(u[9], u[9] - 16.0f, p.z) * smoothstep(u[9] - 24.0f, u[9] - 2.0f, p.z);\n      refl_col += (wmode == 2u ? float3(0.12f, 0.92f, 1.0f) : float3(1.0f, 0.08f, 0.24f)) * tail_ref * (1.05f + 0.55f * trail_glow);\n      float lane = smoothstep(0.10f, 0.05f, abs(dx)) * step(0.55f, fract(p.z * 0.16f));\n      float curb = step(5.95f, abs(dx)) * (step(0.5f, fract(p.z * 0.4f)) > 0.5f ? 1.0f : 0.0f);\n      if (wmode == 0u) {\n        // V1: Deep canyon dusk asphalt + sunset reflections + amber lane stripes\n        refl_col += float3(1.0f, 0.48f, 0.12f) * exp(-abs(dx + 6.4f) * 1.4f) * 0.34f;\n        refl_col += float3(1.0f, 0.26f, 0.14f) * exp(-abs(dx - 6.4f) * 1.4f) * 0.34f;\n        float3 asp = float3(0.022f, 0.019f, 0.025f) + float3(1.0f, 0.78f, 0.30f) * lane * 0.85f;\n        if (abs(dx) > 5.95f) asp = mix(float3(0.88f, 0.82f, 0.72f), float3(0.92f, 0.22f, 0.10f), curb) * 0.58f;\n        col = mix(asp * ao, refl_col * ao, 0.26f + 0.34f * fres);\n      } else if (wmode == 1u) {\n        // V2: Deep arctic mirror-gloss glacier ice sheet reflecting emerald & violet aurora\n        float crack = smoothstep(0.76f, 0.96f, fbmRidged(p.xz * 0.55f));\n        refl_col += float3(0.08f, 0.98f, 0.72f) * exp(-abs(dx + 6.4f) * 1.3f) * 0.52f;\n        refl_col += float3(0.68f, 0.26f, 1.00f) * exp(-abs(dx - 6.4f) * 1.3f) * 0.52f;\n        float3 ice_base = float3(0.026f, 0.072f, 0.135f) + float3(0.32f, 0.78f, 0.98f) * crack * 0.26f + float3(0.42f, 0.95f, 0.88f) * lane * 0.55f;\n        if (abs(dx) > 5.95f) ice_base = mix(float3(0.76f, 0.94f, 1.0f), float3(0.20f, 0.86f, 0.94f), curb) * 0.65f;\n        col = mix(ice_base * ao, refl_col * ao, 0.44f + 0.44f * fres);\n      } else {\n        // V3: Quantum Warp obsidian mag-lev holographic neon grid deck\n        float gx = smoothstep(0.06f, 0.01f, abs(fract(dx * 0.5f) - 0.5f));\n        float gz_l = smoothstep(0.07f, 0.01f, abs(fract(p.z * 0.25f - warp_ph * 0.6f) - 0.5f));\n        float3 grid_col = float3(0.06f, 0.92f, 1.0f) * gx * 0.45f + float3(1.0f, 0.14f, 0.85f) * gz_l * 0.52f;\n        refl_col += float3(0.06f, 0.95f, 1.0f) * exp(-abs(dx + 6.4f) * 1.25f) * 0.68f;\n        refl_col += float3(1.0f, 0.14f, 0.82f) * exp(-abs(dx - 6.4f) * 1.25f) * 0.68f;\n        float3 deck = float3(0.012f, 0.010f, 0.032f) + grid_col + float3(0.22f, 0.96f, 1.0f) * lane * 0.85f;\n        if (abs(dx) > 5.95f) deck = mix(float3(0.08f, 0.96f, 1.0f), float3(1.0f, 0.12f, 0.82f), curb) * 0.88f;\n        col = mix(deck * ao, refl_col * ao, 0.38f + 0.42f * fres);\n      }\n    } else if (bm == 11) {\n      float3 rc = wmode == 0u ? float3(1.0f, 0.54f, 0.14f) : (wmode == 1u ? float3(0.08f, 0.96f, 0.72f) : float3(0.06f, 0.96f, 1.0f));\n      col = rc * (0.35f + 0.65f * ndl);\n    } else if (bm == 12) {\n      float3 rc = wmode == 0u ? float3(0.95f, 0.24f, 0.16f) : (wmode == 1u ? float3(0.64f, 0.24f, 1.0f) : float3(1.0f, 0.14f, 0.84f));\n      col = rc * (0.35f + 0.65f * ndl);\n    } else if (bm == 13) {\n      // V1 Deep sandstone canyon rock strata with sunset rim light\n      float strata = 0.60f + 0.40f * sin(p.y * 2.2f + fbmRidged(float2(p.z * 0.10f, p.y * 0.20f)) * 4.0f);\n      float3 rock = mix(float3(0.09f, 0.032f, 0.022f), float3(0.24f, 0.082f, 0.038f), strata);\n      col = rock * (0.20f + 0.82f * ndl) + float3(1.0f, 0.36f, 0.10f) * fres * 0.42f;\n    } else if (bm == 15) {\n      // V2 Midnight glacier crystalline sapphire ice cliffs with aurora rim glow\n      float facet = 0.60f + 0.40f * fbmRidged(float2(p.z * 0.16f, p.y * 0.28f));\n      float3 glacier = mix(float3(0.035f, 0.115f, 0.225f), float3(0.22f, 0.52f, 0.68f), facet);\n      col = glacier * (0.24f + 0.76f * ndl) + float3(0.10f, 0.98f, 0.70f) * fres * 0.58f;\n    } else if (bm == 16) {\n      // V3 Quantum Warp glowing tunnel rings alternating neon cyan & hot magenta\n      float phase_sel = 0.5f + 0.5f * sin(p.z * 0.22f - warp_ph * 2.6f);\n      float3 ring_c = mix(float3(0.06f, 0.96f, 1.0f), float3(1.0f, 0.12f, 0.86f), phase_sel);\n      col = ring_c * (1.20f + 0.65f * fres);\n    } else if (bm == 17) {\n      // V3 Quantum Warp outer dark obsidian-violet carbon shell\n      float3 env = skyGradient(reflect(rd, n), u, false);\n      col = float3(0.016f, 0.010f, 0.042f) * (0.30f + 0.70f * ndl) + env * fres * 0.48f;\n    } else if (bm == 14) {\n      float3 gc = float3(0.07f, 0.08f, 0.12f) * (0.35f + 0.65f * ndl);\n      if (p.y - trackY(p.z) > 5.5f) gc += accent * 0.95f;\n      col = gc;\n    } else if (bm == 1) {\n      float3 paint = is_ghost ? float3(0.10f, 0.92f, 1.0f) :\n                     (is_r1 ? float3(0.95f, 0.52f, 0.04f) :\n                     (is_r2 ? float3(0.48f, 0.12f, 0.92f) :\n                     (is_r3 ? float3(0.06f, 0.82f, 0.42f) : float3(0.86f, 0.03f, 0.12f))));\n      float spec = pow(max(dot(n, half_v), 0.0f), 72.0f);\n      float3 env = skyGradient(reflect(rd, n), u, false);\n      col = paint * (0.20f + 0.82f * ndl) + env * (0.14f + 0.46f * fres) + float3(1.0f, 0.94f, 0.88f) * spec * 1.15f;\n      if (is_ghost) col = mix(sky, col + (wmode == 2u ? float3(1.0f, 0.16f, 0.92f) : float3(0.12f, 0.94f, 1.0f)) * fres, 0.64f);\n    } else if (bm == 2) {\n      float3 env = skyGradient(reflect(rd, n), u, false);\n      col = mix(float3(0.018f, 0.022f, 0.038f), env * 1.05f, 0.35f + 0.55f * fres);\n    } else if (bm == 3) {\n      col = float3(0.035f, 0.038f, 0.050f) * (0.3f + 0.7f * ndl);\n    } else if (bm == 4) {\n      col = float3(0.024f, 0.024f, 0.028f) * (0.35f + 0.65f * ndl);\n    } else if (bm == 5) {\n      col = float3(0.48f, 0.52f, 0.60f) * (0.35f + 0.65f * ndl) + float3(0.38f) * fres;\n    } else if (bm == 6) {\n      col = float3(1.0f, 0.44f, 0.08f) * 1.50f;\n    } else if (bm == 7) {\n      col = is_ghost ? float3(0.20f, 0.96f, 1.0f) * 2.1f : float3(1.0f, 0.06f, 0.22f) * 2.6f;\n    } else if (bm == 8) {\n      col = (wmode == 2u ? float3(0.16f, 0.94f, 1.0f) : float3(1.0f, 0.54f, 0.14f)) * (1.85f + 0.9f * boost);\n    } else if (bm == 9) {\n      col = float3(0.92f, 0.97f, 1.0f) * 2.4f;\n    }\n    float fog_k = wmode == 2u ? 0.000045f : 0.000072f;\n    float fog = 1.0f - exp(-t * t * fog_k);\n    col = mix(col, skyGradient(rd, u, false), clamp(fog, 0.0f, 0.72f));\n  }\n  // World-reactive tire smoke / ice spray / superposed quantum boost light-ribbons (chase-cam only)\n  if (u[45] > 0.5f) {\n    float slip_k = clamp(hero_slip * 2.8f, 0.25f, 1.4f);\n    float smoke1 = exp(-length((uv - float2(0.06f, -0.34f)) * float2(1.4f, 3.2f)) * 4.5f) * 0.24f * slip_k;\n    float smoke2 = exp(-length((uv - float2(0.21f, -0.31f)) * float2(1.6f, 3.6f)) * 4.2f) * 0.20f * slip_k;\n    if (wmode == 0u) {\n      col += float3(0.88f, 0.62f, 0.46f) * (smoke1 + smoke2) * 0.85f;\n    } else if (wmode == 1u) {\n      col += float3(0.68f, 0.94f, 1.00f) * (smoke1 + smoke2) * 1.45f;\n    } else {\n      // V3 Superposed Dual Cyan & Magenta Quantum Boost Trails\n      float r1 = exp(-abs(uv.y + 0.22f - 0.035f * sin(uv.x * 16.0f + warp_ph * 4.0f)) * 38.0f) * smoothstep(0.45f, 0.02f, abs(uv.x + 0.05f));\n      float r2 = exp(-abs(uv.y + 0.28f + 0.035f * cos(uv.x * 14.0f - warp_ph * 3.6f)) * 38.0f) * smoothstep(0.45f, 0.02f, abs(uv.x - 0.08f));\n      col += float3(0.08f, 0.96f, 1.0f) * r1 * (0.75f * trail_glow);\n      col += float3(1.0f, 0.14f, 0.88f) * r2 * (0.75f * trail_glow);\n    }\n    float q_rib = exp(-abs(uv.y + 0.05f - 0.04f * sin(uv.x * 12.0f + t_sec * 4.2f)) * 44.0f) * smoothstep(0.35f, 0.02f, abs(uv.x + 0.10f));\n    col += accent * q_rib * (0.28f + 0.45f * trail_glow);\n  }\n  col = pow(acesFilm(col), float3(1.0f / 2.2f));\n  uint px = gid.x, py = gid.y;\n  if (u[45] > 0.5f) {\n    // Crisp non-overlapping Top-Left & Top-Right dark-glass HUD backdrops + world-accented borders\n    bool in_hud_l = (px >= 20u && px < 572u && py >= 18u && py < 112u);\n    bool in_hud_r = (px >= 820u && px < 1260u && py >= 18u && py < 112u);\n    if (in_hud_l || in_hud_r) {\n      bool border_l = in_hud_l && (px < 22u || px >= 570u || py < 20u || py >= 110u);\n      bool border_r = in_hud_r && (px < 822u || px >= 1258u || py < 20u || py >= 110u);\n      col = mix(col, float3(0.018f, 0.024f, 0.045f), 0.84f);\n      if (border_l || border_r) {\n        col = mix(accent, float3(1.0f, 1.0f, 1.0f), clamp(u[43] * 0.85f, 0.0f, 0.85f));\n      }\n      // 3-Stage Live Hot-Reload 10s Timeline Progress Bar (px=36..546, py=84..96)\n      if (in_hud_l && py >= 84u && py < 96u && px >= 36u && px < 546u) {\n        float rel = float(px - 36u) / 510.0f;\n        float prog = clamp(u[42], 0.0f, 1.0f);\n        float3 seg_c = rel < 0.3333f ? float3(1.0f, 0.56f, 0.14f) : (rel < 0.6667f ? float3(0.12f, 0.96f, 0.72f) : float3(1.0f, 0.20f, 0.92f));\n        col = (rel <= prog) ? seg_c : (seg_c * 0.22f + float3(0.05f, 0.06f, 0.10f));\n        // Swap boundary ticks at 1/3 (frame 200) and 2/3 (frame 400)\n        if (abs(int(px) - 206) <= 1 || abs(int(px) - 376) <= 1) {\n          col = float3(1.0f, 1.0f, 1.0f);\n        }\n        // Live playhead cursor\n        int head_x = 36 + int(prog * 510.0f);\n        if (abs(int(px) - head_x) <= 2) {\n          col = float3(1.0f, 0.98f, 0.85f);\n        }\n      }\n    }\n  }\n  uint idx = (py * w + px) * 3u;\n  out_rgb[idx]      = uchar(clamp(col.x * 255.0f, 0.0f, 255.0f));\n  out_rgb[idx + 1u] = uchar(clamp(col.y * 255.0f, 0.0f, 255.0f));\n  out_rgb[idx + 2u] = uchar(clamp(col.z * 255.0f, 0.0f, 255.0f));\n}\n"
  let sh: i64 = gpu_shader_load(&msl, "phase_live_3d_hotreload_kernel")
  if sh <= 0i64 || gpu_gfx_live_allocs() != 1i64 {
    return 11i32
  }
  let w: usize = 1280usize
  let h: usize = 720usize
  let rgb_bytes: usize = w * h * 3usize
  let n_cars: usize = 4usize
  let total_frames: usize = 600usize
  let dt: f32 = 0.01666667f32
  let mut err_code: i32 = 0i32
  let mut v1_open_us: f64 = 0.0f64
  let mut swap_12_us: f64 = 0.0f64
  let mut swap_23_us: f64 = 0.0f64
  let mut drift_12: f64 = 0.0f64
  let mut drift_23: f64 = 0.0f64
  let mut p50_ms: f64 = 0.0f64
  let mut p95_ms: f64 = 0.0f64
  let mut max_ms: f64 = 0.0f64
  let mut mean_fps: f64 = 0.0f64
  let mut dropped_frames: usize = 0usize
  let mut final_kmh: f64 = 0.0f64
  let mut final_score: f64 = 0.0f64
  let mut fnv_v1: u64 = 14695981039346656037u64
  let mut fnv_v2: u64 = 14695981039346656037u64
  let mut fnv_v3: u64 = 14695981039346656037u64
  region engine {
    let mut world = DriftWorld::new(n_cars) in engine
    let mut uniforms = alloc<f32>(48usize) in engine
    let mut out_rgb = alloc<u8>(rgb_bytes) in engine
    let mut lbl = alloc<u8>(48usize) in engine
    let mut digits_buf = alloc<u8>(16usize) in engine
    let mut frame_ms = alloc<f64>(total_frames) in engine
    // Seed 4-car tandem formation + immutable @cold chassis metadata
    let hz0: f64 = 48.0f64
    let r1z0: f64 = 62.5f64
    let r2z0: f64 = 73.5f64
    let r3z0: f64 = 84.5f64
    world.pz[0usize] = hz0 as f32
    world.px[0usize] = (track_x(hz0) + 0.85f64) as f32
    world.py[0usize] = track_y(hz0) as f32
    world.yaw[0usize] = (atan2(track_x(hz0 + 2.0f64) - track_x(hz0), 2.0f64) + 0.26f64) as f32
    world.vx[0usize] = 46.0f32
    world.vy[0usize] = 5.4f32
    world.yr[0usize] = 0.20f32
    world.steer[0usize] = -0.24f32
    world.drift_score[0usize] = 1000.0f32
    world.boost[0usize] = 0.20f32
    world.car_id[0usize] = 10001u64
    world.chassis_hash[0usize] = 11400714819323198485u64
    world.pz[1usize] = r1z0 as f32
    world.px[1usize] = (track_x(r1z0) - 2.05f64) as f32
    world.py[1usize] = track_y(r1z0) as f32
    world.yaw[1usize] = (atan2(track_x(r1z0 + 2.0f64) - track_x(r1z0), 2.0f64) + 0.20f64) as f32
    world.vx[1usize] = 45.8f32
    world.vy[1usize] = 3.6f32
    world.yr[1usize] = 0.12f32
    world.steer[1usize] = -0.18f32
    world.drift_score[1usize] = 850.0f32
    world.boost[1usize] = 0.15f32
    world.car_id[1usize] = 10002u64
    world.chassis_hash[1usize] = 14029467366897019727u64
    world.pz[2usize] = r2z0 as f32
    world.px[2usize] = (track_x(r2z0) + 2.05f64) as f32
    world.py[2usize] = track_y(r2z0) as f32
    world.yaw[2usize] = (atan2(track_x(r2z0 + 2.0f64) - track_x(r2z0), 2.0f64) - 0.18f64) as f32
    world.vx[2usize] = 46.2f32
    world.vy[2usize] = -3.2f32
    world.yr[2usize] = -0.10f32
    world.steer[2usize] = 0.15f32
    world.drift_score[2usize] = 820.0f32
    world.boost[2usize] = 0.15f32
    world.car_id[2usize] = 10003u64
    world.chassis_hash[2usize] = 9650029242287828579u64
    world.pz[3usize] = r3z0 as f32
    world.px[3usize] = (track_x(r3z0) - 1.15f64) as f32
    world.py[3usize] = track_y(r3z0) as f32
    world.yaw[3usize] = (atan2(track_x(r3z0 + 2.0f64) - track_x(r3z0), 2.0f64) + 0.14f64) as f32
    world.vx[3usize] = 45.6f32
    world.vy[3usize] = 2.4f32
    world.yr[3usize] = 0.08f32
    world.steer[3usize] = -0.12f32
    world.drift_score[3usize] = 790.0f32
    world.boost[3usize] = 0.15f32
    world.car_id[3usize] = 10004u64
    world.chassis_hash[3usize] = 1609587929392839161u64
    let cold_init: u64 = checksum_cold(&world)
    // Open initial hot-reloadable world module V1 (`world_v1_sunset.dylib`)
    let hr: i64 = open_v1_plugin(&world)
    if hr < 1i64 {
      err_code = 12i32
    } else if hot_reload_epoch(hr) != 1u64 || hot_reload_plugin_version(hr) != 1u32 {
      let _cl0: i32 = hot_reload_close(hr)
      err_code = 13i32
    } else {
      v1_open_us = hot_reload_last_swap_us(hr)
      // Warm up Metal compute pipeline with 4 dispatches before timed 600-frame drive
      for _wu in 0usize..4usize {
        fill_uniforms(uniforms, &world, 0.0f64, 0usize, world.px[0usize] as f64, world.py[0usize] as f64 + 2.48f64, world.pz[0usize] as f64 - 7.4f64, 0.0f64, -0.08f64, 0.0f64, 0.0f64, 1.0f64, 1.35f64)
        let _wrc: i32 = gpu_dispatch_rgb(sh, uniforms, out_rgb, w, h)
      }
      if mode_multiview {
        // Multi-View 360-degree Camera Inspection Sweep across V1 / V2 / V3
        // 1. V1 Sunset Canyon — Rear 3/4 chase view (after 110 frames)
        for f in 0usize..110usize {
          if hot_reload_step(hr, &mut world, dt, f as u64) != 0i32 {
            err_code = 31i32
            break
          }
        }
        if err_code == 0i32 {
          let hx: f64 = world.px[0usize] as f64
          let hy: f64 = world.py[0usize] as f64
          let hz: f64 = world.pz[0usize] as f64
          let cx: f64 = hx - 4.2f64
          let cy: f64 = hy + 2.35f64
          let cz: f64 = hz - 6.6f64
          let dx: f64 = hx - cx
          let dz: f64 = hz + 1.2f64 - cz
          let cyaw: f64 = -atan2(dx, dz)
          let cpitch: f64 = atan2(hy + 0.65f64 - cy, sqrt(dx * dx + dz * dz))
          fill_uniforms(uniforms, &world, 1.83f64, 110usize, cx, cy, cz, cyaw, cpitch, 0.0f64, 0.0f64, 0.0f64, 1.35f64)
          if gpu_dispatch_rgb(sh, uniforms, out_rgb, w, h) != 0i32 || save_ppm("renders/mv_rear34.ppm", "demos/13_phase_live_3d_hotreload/renders/mv_rear34.ppm", w, h, out_rgb) != 0i32 {
            err_code = 32i32
          }
        }
        // 2. Swap to V2 Aurora Ice -> Front 3/4 heroic oncoming view
        if err_code == 0i32 {
          if swap_v2_plugin(hr) != 0i32 {
            err_code = 33i32
          } else {
            for f in 110usize..185usize {
              if hot_reload_step(hr, &mut world, dt, f as u64) != 0i32 {
                err_code = 34i32
                break
              }
            }
            if err_code == 0i32 {
              let hx: f64 = world.px[0usize] as f64
              let hy: f64 = world.py[0usize] as f64
              let hz: f64 = world.pz[0usize] as f64
              let cx: f64 = hx + 3.6f64
              let cy: f64 = hy + 1.95f64
              let cz: f64 = hz + 6.4f64
              let dx: f64 = hx - cx
              let dz: f64 = hz - cz
              let cyaw: f64 = -atan2(dx, dz)
              let cpitch: f64 = atan2(hy + 0.55f64 - cy, sqrt(dx * dx + dz * dz))
              fill_uniforms(uniforms, &world, 3.08f64, 185usize, cx, cy, cz, cyaw, cpitch, 0.0f64, 0.0f64, 0.0f64, 1.35f64)
              if gpu_dispatch_rgb(sh, uniforms, out_rgb, w, h) != 0i32 || save_ppm("renders/mv_front34.ppm", "demos/13_phase_live_3d_hotreload/renders/mv_front34.ppm", w, h, out_rgb) != 0i32 {
                err_code = 35i32
              }
            }
          }
        }
        // 3. Swap to V3 Quantum Warp -> Low side profile view + Aerial bird's-eye view
        if err_code == 0i32 {
          if swap_v3_plugin(hr) != 0i32 {
            err_code = 36i32
          } else {
            for f in 185usize..255usize {
              if hot_reload_step(hr, &mut world, dt, f as u64) != 0i32 {
                err_code = 37i32
                break
              }
            }
            if err_code == 0i32 {
              let hx: f64 = world.px[0usize] as f64
              let hy: f64 = world.py[0usize] as f64
              let hz: f64 = world.pz[0usize] as f64
              // Low side profile
              let cx: f64 = hx + 5.6f64
              let cy: f64 = hy + 1.25f64
              let cz: f64 = hz - 0.6f64
              let dx: f64 = hx - cx
              let dz: f64 = hz - cz
              let cyaw: f64 = -atan2(dx, dz)
              let cpitch: f64 = atan2(hy + 0.50f64 - cy, sqrt(dx * dx + dz * dz))
              fill_uniforms(uniforms, &world, 4.25f64, 255usize, cx, cy, cz, cyaw, cpitch, 0.0f64, 0.0f64, 0.0f64, 1.30f64)
              if gpu_dispatch_rgb(sh, uniforms, out_rgb, w, h) != 0i32 || save_ppm("renders/mv_side.ppm", "demos/13_phase_live_3d_hotreload/renders/mv_side.ppm", w, h, out_rgb) != 0i32 {
                err_code = 38i32
              }
              // Elevated aerial view looking down on the 4-car tandem + track alignment
              if err_code == 0i32 {
                let ax: f64 = hx - 1.2f64
                let ay: f64 = hy + 6.4f64
                let az: f64 = hz - 9.2f64
                let adx: f64 = hx - ax
                let adz: f64 = hz + 5.0f64 - az
                let ayaw: f64 = -atan2(adx, adz)
                let apitch: f64 = atan2(hy + 0.5f64 - ay, sqrt(adx * adx + adz * adz))
                fill_uniforms(uniforms, &world, 4.25f64, 255usize, ax, ay, az, ayaw, apitch, 0.0f64, 0.0f64, 0.0f64, 1.20f64)
                if gpu_dispatch_rgb(sh, uniforms, out_rgb, w, h) != 0i32 || save_ppm("renders/mv_aerial.ppm", "demos/13_phase_live_3d_hotreload/renders/mv_aerial.ppm", w, h, out_rgb) != 0i32 {
                  err_code = 39i32
                }
              }
            }
          }
        }
      } else {
        // Continuous 10-second 600-frame live drive (`v1 -> v2 -> v3`)
        let mut active_ver: usize = 1usize
        let mut active_swap_us: f64 = v1_open_us
        let mut swap_flash_frames: usize = 0usize
        let mut total_ms_acc: f64 = 0.0f64
        for f in 0usize..total_frames {
          let tf0: u64 = now_ns()
          // LIVE MID-DRIVE HOT-SWAP #1 at Frame 200 (t = 3.33s): V1 Sunset -> V2 Aurora Ice
          if f == 200usize {
            let chk_b: f64 = checksum_kinematics(&world)
            let cold_b: u64 = checksum_cold(&world)
            if swap_v2_plugin(hr) != 0i32 {
              err_code = 14i32
              break
            }
            swap_12_us = hot_reload_last_swap_us(hr)
            if hot_reload_epoch(hr) != 2u64 || hot_reload_plugin_version(hr) != 2u32 {
              err_code = 15i32
              break
            }
            let chk_a: f64 = checksum_kinematics(&world)
            let cold_a: u64 = checksum_cold(&world)
            drift_12 = abs(chk_a - chk_b)
            if !(drift_12 == 0.0f64) || cold_a != cold_b || cold_a != cold_init {
              err_code = 16i32
              break
            }
            active_ver = 2usize
            active_swap_us = swap_12_us
            swap_flash_frames = 48usize
          }
          // LIVE MID-DRIVE HOT-SWAP #2 at Frame 400 (t = 6.67s): V2 Aurora Ice -> V3 Quantum Warp
          if f == 400usize {
            let chk_b: f64 = checksum_kinematics(&world)
            let cold_b: u64 = checksum_cold(&world)
            if swap_v3_plugin(hr) != 0i32 {
              err_code = 17i32
              break
            }
            swap_23_us = hot_reload_last_swap_us(hr)
            if hot_reload_epoch(hr) != 3u64 || hot_reload_plugin_version(hr) != 3u32 {
              err_code = 18i32
              break
            }
            let chk_a: f64 = checksum_kinematics(&world)
            let cold_a: u64 = checksum_cold(&world)
            drift_23 = abs(chk_a - chk_b)
            if !(drift_23 == 0.0f64) || cold_a != cold_b || cold_a != cold_init {
              err_code = 19i32
              break
            }
            active_ver = 3usize
            active_swap_us = swap_23_us
            swap_flash_frames = 48usize
          }
          // Step live hot-loaded world plugin physics & shader uniforms
          if hot_reload_step(hr, &mut world, dt, f as u64) != 0i32 {
            err_code = 20i32
            break
          }
          let t_sec: f64 = f as f64 / 60.0f64
          let hx: f64 = world.px[0usize] as f64
          let hy: f64 = world.py[0usize] as f64
          let hz: f64 = world.pz[0usize] as f64
          let rdx: f64 = track_x(hz + 1.5f64) - track_x(hz)
          let ryaw: f64 = atan2(rdx, 1.5f64)
          let hero_slip: f64 = atan2(world.vy[0usize] as f64, world.vx[0usize] as f64)
          let cam_heading: f64 = ryaw * 0.65f64 + 0.055f64
          let cam_roll: f64 = clamp_f64(-hero_slip * 0.14f64, -0.055f64, 0.055f64)
          let cam_x: f64 = hx - 7.35f64 * sin(cam_heading) - 0.35f64
          let cam_y: f64 = hy + 2.48f64
          let cam_z: f64 = hz - 7.35f64 * cos(cam_heading)
          let flash_v: f64 = if swap_flash_frames > 0usize {
            swap_flash_frames = swap_flash_frames - 1usize
            swap_flash_frames as f64 / 48.0f64
          } else {
            0.0f64
          }
          let focal_v: f64 = if active_ver == 3usize {
            1.22f64
          } else {
            1.35f64
          }
          fill_uniforms(uniforms, &world, t_sec, f, cam_x, cam_y, cam_z, -cam_heading, -0.075f64, cam_roll, flash_v, 1.0f64, focal_v)
          if gpu_dispatch_rgb(sh, uniforms, out_rgb, w, h) != 0i32 {
            err_code = 21i32
            break
          }
          let kmh: f64 = world.vx[0usize] as f64 * 3.6f64
          let slip_deg: f64 = abs(hero_slip) * 57.29578f64
          let grip: f64 = world.grip_mu[0usize] as f64
          let score: f64 = world.drift_score[0usize] as f64
          let ep: u64 = hot_reload_epoch(hr)
          stamp_hud(out_rgb, w, h, active_ver, ep, active_swap_us, kmh, slip_deg, grip, score, f, dropped_frames, lbl, digits_buf)
          let tf1: u64 = now_ns()
          let dt_ms: f64 = (tf1 - tf0) as f64 / 1000000.0f64
          frame_ms[f] = dt_ms
          total_ms_acc = total_ms_acc + dt_ms
          if dt_ms > 16.66667f64 {
            dropped_frames = dropped_frames + 1usize
          }
          if mode_stream {
            let nw: i64 = write_stdout_bytes(out_rgb)
            if nw != rgb_bytes as i64 {
              err_code = 22i32
              break
            }
          } else {
            // Capture 3 matching keyframes (one in each live hot-swapped world)
            if f == 156usize {
              let mut h1: u64 = 14695981039346656037u64
              for bi in 0usize..rgb_bytes {
                h1 = wrapping_mul(h1 ^ out_rgb[bi] as u64, 1099511628211u64)
              }
              fnv_v1 = h1
              if !mode_no_ppm {
                if save_ppm("renders/v1_sunset.ppm", "demos/13_phase_live_3d_hotreload/renders/v1_sunset.ppm", w, h, out_rgb) != 0i32 {
                  err_code = 23i32
                  break
                }
              }
            } else if f == 258usize {
              let mut h2: u64 = 14695981039346656037u64
              for bi in 0usize..rgb_bytes {
                h2 = wrapping_mul(h2 ^ out_rgb[bi] as u64, 1099511628211u64)
              }
              fnv_v2 = h2
              if !mode_no_ppm {
                if save_ppm("renders/v2_aurora_ice.ppm", "demos/13_phase_live_3d_hotreload/renders/v2_aurora_ice.ppm", w, h, out_rgb) != 0i32 {
                  err_code = 24i32
                  break
                }
              }
            } else if f == 468usize {
              let mut h3: u64 = 14695981039346656037u64
              for bi in 0usize..rgb_bytes {
                h3 = wrapping_mul(h3 ^ out_rgb[bi] as u64, 1099511628211u64)
              }
              fnv_v3 = h3
              if !mode_no_ppm {
                if save_ppm("renders/v3_quantum_warp.ppm", "demos/13_phase_live_3d_hotreload/renders/v3_quantum_warp.ppm", w, h, out_rgb) != 0i32 {
                  err_code = 25i32
                  break
                }
              }
            }
          }
        }
        if err_code == 0i32 {
          if checksum_cold(&world) != cold_init {
            err_code = 26i32
          } else {
            final_kmh = world.vx[0usize] as f64 * 3.6f64
            final_score = world.drift_score[0usize] as f64
            sort_f64(frame_ms, total_frames)
            p50_ms = frame_ms[299usize]
            p95_ms = frame_ms[569usize]
            max_ms = frame_ms[599usize]
            mean_fps = 1000.0f64 * total_frames as f64 / total_ms_acc
          }
        }
      }
      let rc_cl: i32 = hot_reload_close(hr)
      if rc_cl != 0i32 && err_code == 0i32 {
        err_code = 27i32
      }
    }
  }
  gpu_shader_free(sh)
  if err_code != 0i32 {
    return err_code
  }
  let hr_la: i64 = hot_reload_live_allocs()
  let hr_lb: i64 = hot_reload_live_bytes()
  let gfx_la: i64 = gpu_gfx_live_allocs()
  if hr_la != 0i64 || hr_lb != 0i64 || gfx_la != 0i64 {
    return 99i32
  }
  if !mode_stream {
    if mode_multiview {
      print_str("[MultiView] Wrote mv_rear34.ppm, mv_front34.ppm, mv_side.ppm, mv_aerial.ppm (0 leaks)")
    } else {
      print_str("[Live .dylib Hot-Reload Telemetry]")
      print_str("  v1_sunset_open_us:")
      print_f64(v1_open_us)
      print_str("  swap_v1_to_v2_us:")
      print_f64(swap_12_us)
      print_str("  swap_v2_to_v3_us:")
      print_f64(swap_23_us)
      print_str("  kinematic_drift_v1_to_v2:")
      print_f64(drift_12)
      print_str("  kinematic_drift_v2_to_v3:")
      print_f64(drift_23)
      print_str("[600-Frame 1280x720 Metal PBR Drive]")
      print_str("  frame_p50_ms:")
      print_f64(p50_ms)
      print_str("  frame_p95_ms:")
      print_f64(p95_ms)
      print_str("  frame_max_ms:")
      print_f64(max_ms)
      print_str("  sustained_mean_fps:")
      print_f64(mean_fps)
      print_str("  dropped_frames_over_16_67ms:")
      print_i64(dropped_frames as i64)
      print_str("  final_hero_kmh:")
      print_f64(final_kmh)
      print_str("  final_drift_score:")
      print_f64(final_score)
      print_str("  fnv_v1_lo:")
      print_i64((fnv_v1 & 2147483647u64) as i64)
      print_str("  fnv_v2_lo:")
      print_i64((fnv_v2 & 2147483647u64) as i64)
      print_str("  fnv_v3_lo:")
      print_i64((fnv_v3 & 2147483647u64) as i64)
      print_str("[Zero-Leak Gate]")
      print_str("  hot_reload_live_allocs:")
      print_i64(hr_la)
      print_str("  hot_reload_live_bytes:")
      print_i64(hr_lb)
      print_str("  gpu_gfx_live_allocs:")
      print_i64(gfx_la)
      if fnv_v1 == fnv_v2 || fnv_v2 == fnv_v3 || fnv_v1 == fnv_v3 {
        return 98i32
      }
      print_str("PASS: Demo 13 Live <1ms .dylib Hot-Reload 3D Drift Engine Complete (0 leaks)!")
    }
  }
  0i32
}
