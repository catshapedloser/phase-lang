// Sprint V2.7: PhaseDrift 3D ULTRA — 100% Pure Native `.ph` Metal PBR Engine
// ZERO `extern "C"`, ZERO standalone `.m` harness, ZERO external `.metal` file!
//
// Combines:
//   1. Pure-Phase Pacejka Magic-Formula 3D drift physics + 4-car AI tandem +
//      Quantum Ghost Twin simulation (`region` arena, 0 heap churn)
//   2. Native `gpu_shader_load` + `gpu_dispatch_rgb` smooth-CSG Metal PBR at `1280x720`
//      (sculpted widebody fastback supercars, carved wheel wells, cambered tires,
//       alloy rims, glowing brake calipers, smoked-mirror canopy, rain-slick asphalt
//       reflections, FBM ridged twilight cliffs, grounded Neo-Tokyo bay skyline,
//       volumetric tire smoke, cyan Quantum Ghost light-ribbon, ACES filmic tonemap)
//   3. Pure-Phase bitmap HUD text overlay + native `write_bytes` P6 PPM export
//   4. Deterministic zero-leak gate (`bitnet`, `mpo`, `gpu_gfx` == 0)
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

fn pacejka_lat(slip: f64, fz: f64, mu: f64) -> f64 {
  let b: f64 = 10.5f64
  let c: f64 = 1.65f64
  let e: f64 = -0.35f64
  let ba: f64 = b * slip
  let phi: f64 = ba - e * (ba - atan(ba))
  mu * fz * sin(c * atan(phi))
}

// Step one car's coupled 3D Pacejka drift dynamics (lateral/longitudinal weight transfer,
// front/rear tire slip angles, counter-steer drift control, and drift score).
fn step_car_pacejka(car_x: &mut [f64], car_y: &mut [f64], car_z: &mut [f64], car_yaw: &mut [f64], car_vx: &mut [f64], car_vy: &mut [f64], car_yr: &mut [f64], car_steer: &mut [f64], car_score: &mut [f64], idx: usize, target_lane_off: f64, target_speed: f64, mu: f64, dt: f64) {
  let z: f64 = car_z[idx]
  let x: f64 = car_x[idx]
  let yaw: f64 = car_yaw[idx]
  let vx: f64 = car_vx[idx]
  let vy: f64 = car_vy[idx]
  let yr: f64 = car_yr[idx]
  let look_z: f64 = z + 9.0f64
  let target_x: f64 = track_x(look_z) + target_lane_off
  let road_dx: f64 = track_x(z + 2.0f64) - track_x(z)
  let road_yaw: f64 = atan2(road_dx, 2.0f64)
  let lat_err: f64 = target_x - x
  let desired_yaw: f64 = road_yaw + clamp_f64(lat_err * 0.065f64, -0.52f64, 0.52f64)
  let mut yaw_err: f64 = desired_yaw - yaw
  let steer_cmd: f64 = clamp_f64(yaw_err * 1.15f64 - yr * 0.24f64, -0.62f64, 0.62f64)
  let v_long: f64 = if vx > 8.0f64 {
    vx
  } else {
    8.0f64
  }
  let lf: f64 = 1.34f64
  let lr: f64 = 1.32f64
  let mass: f64 = 1280.0f64
  let iz: f64 = 2150.0f64
  let alpha_f: f64 = steer_cmd - atan2(vy + lf * yr, v_long)
  let alpha_r: f64 = -atan2(vy - lr * yr, v_long)
  let throttle_acc: f64 = clamp_f64((target_speed - vx) * 1.8f64, -6.5f64, 7.5f64)
  let wt_shift: f64 = clamp_f64(throttle_acc * 140.0f64, -1800.0f64, 1800.0f64)
  let fz_f: f64 = mass * 4.905f64 - wt_shift
  let fz_r: f64 = mass * 4.905f64 + wt_shift
  let fy_f: f64 = pacejka_lat(alpha_f, fz_f, mu)
  let fy_r: f64 = pacejka_lat(alpha_r, fz_r, mu * 0.88f64)
  let ax: f64 = throttle_acc - 0.00055f64 * vx * vx + vy * yr * 0.25f64
  let ay: f64 = (fy_f * cos(steer_cmd) + fy_r) / mass - vx * yr
  let yaw_acc: f64 = (lf * fy_f * cos(steer_cmd) - lr * fy_r) / iz
  let nx_v: f64 = clamp_f64(vx + ax * dt, 22.0f64, 64.0f64)
  let ny_v: f64 = clamp_f64(vy + ay * dt, -18.0f64, 18.0f64)
  let n_yr: f64 = clamp_f64(yr + yaw_acc * dt, -2.4f64, 2.4f64)
  let n_yaw: f64 = yaw + n_yr * dt
  let wx: f64 = nx_v * sin(n_yaw) + ny_v * cos(n_yaw)
  let wz: f64 = nx_v * cos(n_yaw) - ny_v * sin(n_yaw)
  let new_z: f64 = z + (if wz > 12.0f64 {
    wz
  } else {
    12.0f64
  }) * dt
  let center_x: f64 = track_x(new_z)
  let new_x: f64 = clamp_f64(x + wx * dt, center_x - 2.6f64, center_x + 2.6f64)
  car_x[idx] = new_x
  car_y[idx] = track_y(new_z)
  car_z[idx] = new_z
  car_yaw[idx] = n_yaw
  car_vx[idx] = nx_v
  car_vy[idx] = ny_v
  car_yr[idx] = n_yr
  car_steer[idx] = steer_cmd
  let slip_abs: f64 = abs(atan2(ny_v, nx_v))
  car_score[idx] = car_score[idx] + slip_abs * nx_v * 18.0f64 * dt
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

fn draw_bytes(rgb: &mut [u8], w: usize, h: usize, x0: usize, y0: usize, text: &[u8], len: usize, sc: usize, r: u8, g: u8, b: u8) {
  for i in 0usize..len {
    draw_char(rgb, w, h, x0 + i * 6usize * sc, y0, text[i], sc, r, g, b)
  }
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
  n
}

pub fn main() -> i32 {
  print_str("=== PhaseDrift 3D ULTRA: 100% Pure Native .ph Metal PBR (ZERO extern C) ===")
  let msl: str = "#include <metal_stdlib>\nusing namespace metal;\nstatic inline float smin(float a, float b, float k) {\n  float h = clamp(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);\n  return mix(b, a, h) - k * h * (1.0f - h);\n}\nstatic inline float sdBox(float3 p, float3 b) {\n  float3 q = abs(p) - b;\n  return length(max(q, 0.0f)) + min(max(q.x, max(q.y, q.z)), 0.0f);\n}\nstatic inline float sdRoundBox(float3 p, float3 b, float r) {\n  float3 q = abs(p) - b;\n  return length(max(q, 0.0f)) + min(max(q.x, max(q.y, q.z)), 0.0f) - r;\n}\nstatic inline float sdCylinderX(float3 p, float r, float h) {\n  float2 d = abs(float2(length(p.yz), p.x)) - float2(r, h);\n  return min(max(d.x, d.y), 0.0f) + length(max(d, 0.0f));\n}\nstatic inline float2 rot2(float2 p, float a) {\n  float c = cos(a), s = sin(a);\n  return float2(c * p.x - s * p.y, s * p.x + c * p.y);\n}\nstatic inline float trackX(float z) {\n  return 10.5f * sin(z * 0.042f) + 3.8f * sin(z * 0.092f);\n}\nstatic inline float trackY(float z) {\n  return 2.0f * sin(z * 0.032f);\n}\nstatic inline float hash12(float2 p) {\n  float3 p3 = fract(float3(p.xyx) * 0.1031f);\n  p3 += dot(p3, p3.yzx + 33.33f);\n  return fract((p3.x + p3.y) * p3.z);\n}\nstatic inline float noise2(float2 p) {\n  float2 i = floor(p);\n  float2 f = fract(p);\n  f = f * f * (3.0f - 2.0f * f);\n  return mix(mix(hash12(i), hash12(i + float2(1.0f, 0.0f)), f.x),\n             mix(hash12(i + float2(0.0f, 1.0f)), hash12(i + float2(1.0f, 1.0f)), f.x), f.y);\n}\nstatic inline float fbmRidged(float2 p) {\n  float v = 0.0f, a = 0.55f;\n  for (int i = 0; i < 4; ++i) {\n    float n = 1.0f - abs(noise2(p) * 2.0f - 1.0f);\n    v += a * n * n;\n    p = p * 2.15f + float2(13.7f, 7.3f);\n    a *= 0.48f;\n  }\n  return v;\n}\nstruct CarHit { float d; int mat; };\nstatic inline CarHit mapCar(float3 wp, float3 cpos, float yaw, float steer, float t_sec) {\n  float3 q = wp - cpos;\n  float bnd = length(q - float3(0.0f, 0.55f, 0.0f)) - 3.1f;\n  if (bnd > 0.6f) return { bnd, 0 };\n  q.xz = rot2(q.xz, -yaw);\n  float3 p_body = q - float3(0.0f, 0.43f, 0.0f);\n  float nose_taper = mix(0.94f, 1.03f, smoothstep(2.0f, -1.5f, p_body.z));\n  float hood_drop = smoothstep(0.45f, 2.25f, p_body.z) * 0.14f;\n  float3 b_ext = float3(0.96f * nose_taper, 0.23f - hood_drop * 0.35f, 2.16f);\n  float d_body = sdRoundBox(p_body + float3(0.0f, hood_drop * 0.45f, 0.0f), b_ext, 0.045f);\n  float3 p_ar = float3(abs(q.x) - 0.96f, q.y - 0.39f, q.z + 1.32f);\n  float3 p_af = float3(abs(q.x) - 0.94f, q.y - 0.38f, q.z - 1.34f);\n  float d_arch = min(sdRoundBox(p_ar, float3(0.16f, 0.21f, 0.50f), 0.04f),\n                     sdRoundBox(p_af, float3(0.15f, 0.20f, 0.46f), 0.04f));\n  d_body = smin(d_body, d_arch, 0.06f);\n  float d_well_r = sdCylinderX(float3(abs(q.x) - 1.02f, q.y - 0.33f, q.z + 1.32f), 0.40f, 0.24f);\n  float d_well_f = sdCylinderX(float3(abs(q.x) - 1.01f, q.y - 0.33f, q.z - 1.34f), 0.39f, 0.24f);\n  d_body = max(d_body, -min(d_well_r, d_well_f));\n  float3 p_cab = q - float3(0.0f, 0.84f, -0.22f);\n  float cab_taper = mix(0.84f, 0.65f, clamp((p_cab.y + 0.1f) * 2.5f, 0.0f, 1.0f));\n  float fastback = smoothstep(-0.2f, -1.55f, p_cab.z) * 0.20f;\n  float d_cab = sdRoundBox(float3(p_cab.x / cab_taper, p_cab.y + fastback, p_cab.z),\n                           float3(0.75f, 0.19f, 1.05f), 0.045f);\n  float d_shell = smin(d_body, d_cab, 0.03f);\n  float d_trim = sdRoundBox(q - float3(0.0f, 0.14f, 0.02f), float3(1.06f, 0.035f, 2.23f), 0.015f);\n  float d_diff = sdBox(q - float3(0.0f, 0.24f, -2.18f), float3(0.72f, 0.10f, 0.08f));\n  float d_wing_b = sdRoundBox(q - float3(0.0f, 1.15f, -1.96f), float3(1.10f, 0.022f, 0.18f), 0.01f);\n  float d_wing_u = sdBox(float3(abs(q.x) - 0.46f, q.y - 0.88f, q.z + 1.90f), float3(0.025f, 0.27f, 0.09f));\n  d_trim = min(min(d_trim, d_diff), min(d_wing_b, d_wing_u));\n  float d_oled = sdRoundBox(float3(abs(q.x) - 0.56f, q.y - 0.53f, q.z + 2.21f), float3(0.28f, 0.028f, 0.025f), 0.008f);\n  float d_cbar = sdRoundBox(q - float3(0.0f, 0.53f, -2.21f), float3(0.84f, 0.012f, 0.02f), 0.005f);\n  d_oled = min(d_oled, d_cbar);\n  float3 pw_r = float3(abs(q.x) - 0.99f, q.y - 0.33f, q.z + 1.32f);\n  pw_r.xy = rot2(pw_r.xy, -0.09f);\n  float d_wr = sdCylinderX(pw_r, 0.33f, 0.16f);\n  float d_rim_r = sdCylinderX(pw_r, 0.21f, 0.168f);\n  float d_cal_r = sdCylinderX(pw_r, 0.13f, 0.175f);\n  float3 pw_f = float3(abs(q.x) - 0.98f, q.y - 0.32f, q.z - 1.34f);\n  float sx = q.x >= 0.0f ? 1.0f : -1.0f;\n  pw_f.xz = rot2(pw_f.xz, -steer * sx);\n  pw_f.xy = rot2(pw_f.xy, -0.08f);\n  float d_wf = sdCylinderX(pw_f, 0.32f, 0.15f);\n  float d_rim_f = sdCylinderX(pw_f, 0.20f, 0.158f);\n  float d_cal_f = sdCylinderX(pw_f, 0.12f, 0.165f);\n  float d_tire = min(d_wr, d_wf);\n  float d_rim = min(d_rim_r, d_rim_f);\n  float d_cal = min(d_cal_r, d_cal_f);\n  float fl = 0.34f + 0.12f * sin(t_sec * 42.0f);\n  float3 p_fl = float3(abs(q.x) - 0.44f, q.y - 0.21f, q.z + 2.28f + fl * 0.5f);\n  float d_flame = sdRoundBox(p_fl, float3(0.048f, 0.042f, fl * 0.5f), 0.03f);\n  CarHit res = { d_shell, (q.y > 0.68f && q.z > -1.40f && q.z < 0.78f) ? 2 : 1 };\n  if (d_trim < res.d)  { res.d = d_trim; res.mat = 3; }\n  if (d_tire < res.d)  { res.d = d_tire; res.mat = 4; }\n  if (d_rim < res.d)   { res.d = d_rim;  res.mat = 5; }\n  if (d_cal < res.d)   { res.d = d_cal;  res.mat = 6; }\n  if (d_oled < res.d)  { res.d = d_oled; res.mat = 7; }\n  if (d_flame < res.d) { res.d = d_flame; res.mat = 8; }\n  return res;\n}\nstruct WorldHit { float d; int mat; };\nstatic inline WorldHit mapWorld(float3 p, constant float* u) {\n  float t_sec = u[0];\n  uint pal = (uint)(u[1] + 0.5f);\n  float tx = trackX(p.z);\n  float ty = trackY(p.z);\n  float dx = p.x - tx;\n  float dy = p.y - ty;\n  float road_w = 6.6f;\n  float d_road = max(abs(dx) - road_w, max(dy, -dy - 0.8f));\n  float d_rail_l = sdBox(float3(dx + road_w, dy - 0.40f, 0.0f), float3(0.16f, 0.40f, 1e4f));\n  float d_rail_r = sdBox(float3(dx - road_w, dy - 0.40f, 0.0f), float3(0.16f, 0.40f, 1e4f));\n  float d_cliff = 1e4f;\n  if (pal != 2u) {\n    float ridge = fbmRidged(float2(p.z * 0.045f, p.y * 0.10f)) * 6.5f;\n    float cliff_wall = (road_w + 5.5f + ridge) + dx;\n    d_cliff = max(cliff_wall, p.y - (ty + 15.0f + ridge * 1.1f));\n  }\n  float gz = fmod(p.z + 17.0f, 34.0f) - 17.0f;\n  float d_gan_l = sdBox(float3(dx + road_w + 0.1f, dy - 2.9f, gz), float3(0.20f, 2.9f, 0.20f));\n  float d_gan_r = sdBox(float3(dx - road_w - 0.1f, dy - 2.9f, gz), float3(0.20f, 2.9f, 0.20f));\n  float d_gan_t = sdBox(float3(dx, dy - 5.8f, gz), float3(road_w + 0.3f, 0.20f, 0.24f));\n  float d_gantry = min(d_gan_t, min(d_gan_l, d_gan_r));\n  WorldHit hit = { d_road, 10 };\n  if (d_rail_l < hit.d) { hit.d = d_rail_l; hit.mat = 11; }\n  if (d_rail_r < hit.d) { hit.d = d_rail_r; hit.mat = 12; }\n  if (d_cliff  < hit.d) { hit.d = d_cliff;  hit.mat = 13; }\n  if (d_gantry < hit.d) { hit.d = d_gantry; hit.mat = 14; }\n  CarHit ch  = mapCar(p, float3(u[7],  u[8],  u[9]),  u[10], u[11], t_sec);\n  if (ch.d  < hit.d) { hit.d = ch.d;  hit.mat = ch.mat; }\n  CarHit cr1 = mapCar(p, float3(u[16], u[17], u[18]), u[19], -0.22f, t_sec);\n  if (cr1.d < hit.d) { hit.d = cr1.d; hit.mat = cr1.mat + 30; }\n  CarHit cr2 = mapCar(p, float3(u[20], u[21], u[22]), u[23],  0.18f, t_sec);\n  if (cr2.d < hit.d) { hit.d = cr2.d; hit.mat = cr2.mat + 40; }\n  CarHit cr3 = mapCar(p, float3(u[24], u[25], u[26]), u[27], -0.15f, t_sec);\n  if (cr3.d < hit.d) { hit.d = cr3.d; hit.mat = cr3.mat + 50; }\n  CarHit cg  = mapCar(p, float3(u[12], u[13], u[14]), u[15], u[11], t_sec);\n  if (cg.d  < hit.d) { hit.d = cg.d;  hit.mat = cg.mat + 20; }\n  return hit;\n}\nstatic inline float3 calcNormal(float3 p, constant float* u) {\n  float2 e = float2(0.012f, 0.0f);\n  float d = mapWorld(p, u).d;\n  return normalize(float3(\n    d - mapWorld(p - e.xyy, u).d,\n    d - mapWorld(p - e.yxy, u).d,\n    d - mapWorld(p - e.yyx, u).d\n  ));\n}\nstatic inline float3 skyGradient(float3 rd, uint pal, float t_sec) {\n  float h = clamp(rd.y * 1.55f + 0.06f, 0.0f, 1.0f);\n  float3 zenith = pal == 1u ? float3(0.015f, 0.045f, 0.08f) : (pal == 2u ? float3(0.012f, 0.010f, 0.045f) : float3(0.022f, 0.030f, 0.085f));\n  float3 mid    = pal == 1u ? float3(0.035f, 0.22f, 0.28f)  : (pal == 2u ? float3(0.12f, 0.04f, 0.26f)   : float3(0.11f, 0.065f, 0.22f));\n  float3 horiz  = pal == 1u ? float3(0.10f, 0.55f, 0.52f)   : (pal == 2u ? float3(0.45f, 0.12f, 0.65f)   : float3(0.75f, 0.20f, 0.16f));\n  float3 col = h < 0.35f ? mix(horiz, mid, h / 0.35f) : mix(mid, zenith, pow((h - 0.35f) / 0.65f, 0.75f));\n  if (rd.y > 0.16f) {\n    float2 suv = floor(rd.xy * 260.0f);\n    if (hash12(suv) > 0.994f) col += float3(0.7f, 0.8f, 1.0f) * smoothstep(0.16f, 0.45f, rd.y);\n  }\n  if (pal == 0u) {\n    float3 sdir = normalize(float3(0.35f, 0.14f, 0.92f));\n    float sd = max(dot(rd, sdir), 0.0f);\n    col += float3(1.0f, 0.35f, 0.12f) * pow(sd, 28.0f) * 0.9f;\n    col += float3(1.0f, 0.78f, 0.42f) * smoothstep(0.9965f, 0.9988f, sd) * 1.4f;\n  } else if (pal == 1u && rd.y > 0.05f) {\n    float aur = sin(rd.x * 7.5f + t_sec * 0.5f + noise2(rd.xy * 4.0f) * 3.0f);\n    col += float3(0.10f, 0.95f, 0.62f) * exp(-abs(aur) * 3.5f) * smoothstep(0.05f, 0.35f, rd.y) * 0.55f;\n  }\n  return col;\n}\nstatic inline float3 skyBackground(float3 rd, uint pal, float t_sec) {\n  float3 col = skyGradient(rd, pal, t_sec);\n  if (pal == 0u && rd.y < 0.11f) {\n    if (rd.y < 0.0f) {\n      float depth = clamp(-rd.y * 5.0f, 0.0f, 1.0f);\n      float wave = noise2(float2(rd.x * 24.0f, -1.2f / (rd.y - 0.03f) + t_sec * 2.5f));\n      float rip = 0.5f + 0.5f * sin(-8.0f / (rd.y - 0.025f) + wave * 4.5f + t_sec * 2.5f);\n      float sun_glint = pow(max(1.0f - abs(rd.x - 0.34f) * 3.0f, 0.0f), 4.0f);\n      col = mix(float3(0.024f, 0.032f, 0.072f), float3(0.008f, 0.014f, 0.036f), depth);\n      col += float3(0.42f, 0.16f, 0.24f) * rip * (0.12f + 0.35f * sun_glint);\n      col += float3(1.0f, 0.58f, 0.26f) * sun_glint * (0.25f + 0.55f * rip) * (1.0f - 0.5f * depth);\n    } else {\n      float bx = rd.x * 26.0f + 12.0f;\n      float bid = floor(bx);\n      float bh = 0.015f + 0.068f * hash12(float2(bid, 4.7f));\n      if (rd.y < bh) {\n        col = mix(float3(0.025f, 0.028f, 0.055f), col, 0.30f);\n        float2 wuv = float2(fract(bx) * 5.0f, rd.y * 150.0f);\n        if (fract(wuv.x) > 0.38f && fract(wuv.y) > 0.44f && hash12(floor(wuv) + bid) > 0.62f) {\n          float warm = hash12(float2(bid, floor(wuv.y)));\n          col += (warm > 0.45f ? float3(1.0f, 0.65f, 0.22f) : float3(0.20f, 0.82f, 1.0f)) * 0.55f;\n        }\n      }\n    }\n  }\n  return col;\n}\nstatic inline float3 acesFilm(float3 x) {\n  return clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f);\n}\nkernel void phasedrift_ultra_native_kernel(\n  device uchar* out_rgb [[buffer(0)]],\n  constant float* u [[buffer(1)]],\n  constant uint2* dims [[buffer(2)]],\n  uint2 gid [[thread_position_in_grid]]\n) {\n  uint w = dims->x;\n  uint h = dims->y;\n  if (gid.x >= w || gid.y >= h) return;\n  float t_sec = u[0];\n  uint pal = (uint)(u[1] + 0.5f);\n  float2 res = float2(float(w), float(h));\n  float2 uv = (float2(float(gid.x), float(h - 1u - gid.y)) - 0.5f * res) / res.y;\n  float3 ro = float3(u[2], u[3], u[4]);\n  float3 rd = normalize(float3(uv.x, uv.y - 0.08f, 1.35f));\n  rd.xy = rot2(rd.xy, u[6]);\n  rd.xz = rot2(rd.xz, u[5]);\n  float t = 0.0f;\n  WorldHit hit = { 1e5f, 0 };\n  for (int i = 0; i < 72; ++i) {\n    float3 p = ro + rd * t;\n    hit = mapWorld(p, u);\n    if (hit.d < 0.012f || t > 105.0f) break;\n    t += hit.d * 0.85f;\n  }\n  float3 sky = skyBackground(rd, pal, t_sec);\n  float3 col = sky;\n  if (t < 105.0f) {\n    float3 p = ro + rd * t;\n    float3 n = calcNormal(p, u);\n    float3 sun_dir = normalize(float3(0.35f, 0.35f, 0.86f));\n    float3 half_v = normalize(sun_dir - rd);\n    float ndl = max(dot(n, sun_dir), 0.0f);\n    float fres = pow(1.0f - max(dot(n, -rd), 0.0f), 4.0f);\n    float ao = 1.0f;\n    if (hit.mat == 10) {\n      ao *= smoothstep(0.85f, 2.35f, length(p.xz - float2(u[7],  u[9])));\n      ao *= smoothstep(0.85f, 2.25f, length(p.xz - float2(u[16], u[18])));\n      ao *= smoothstep(0.85f, 2.25f, length(p.xz - float2(u[20], u[22])));\n      ao *= smoothstep(0.85f, 2.25f, length(p.xz - float2(u[24], u[26])));\n      ao = mix(0.18f, 1.0f, ao);\n    }\n    int bm = hit.mat >= 50 ? hit.mat - 50 : (hit.mat >= 40 ? hit.mat - 40 : (hit.mat >= 30 ? hit.mat - 30 : (hit.mat >= 20 ? hit.mat - 20 : hit.mat)));\n    bool is_ghost = (hit.mat >= 20 && hit.mat < 30);\n    bool is_r1 = (hit.mat >= 30 && hit.mat < 40);\n    bool is_r2 = (hit.mat >= 40 && hit.mat < 50);\n    bool is_r3 = (hit.mat >= 50);\n    if (bm == 10) {\n      float rip = noise2(p.xz * 3.2f) * 0.03f;\n      float3 nr = normalize(n + float3(rip, 0.0f, rip));\n      float3 refl_col = skyGradient(reflect(rd, nr), pal, t_sec) * 0.38f;\n      float dx = p.x - trackX(p.z);\n      float tail_ref = exp(-abs(p.x - u[7]) * 1.4f) * smoothstep(u[9], u[9] - 15.0f, p.z) * smoothstep(u[9] - 22.0f, u[9] - 2.0f, p.z);\n      refl_col += float3(1.0f, 0.08f, 0.24f) * tail_ref * 1.15f;\n      refl_col += float3(0.10f, 0.85f, 1.0f) * exp(-abs(dx + 6.4f) * 1.5f) * 0.42f;\n      refl_col += float3(1.0f, 0.14f, 0.52f) * exp(-abs(dx - 6.4f) * 1.5f) * 0.42f;\n      float lane = smoothstep(0.10f, 0.05f, abs(dx)) * step(0.55f, fract(p.z * 0.16f));\n      float curb = step(5.95f, abs(dx)) * (step(0.5f, fract(p.z * 0.4f)) > 0.5f ? 1.0f : 0.0f);\n      float3 asp = float3(0.025f, 0.028f, 0.040f) + float3(0.9f, 0.78f, 0.35f) * lane * 0.7f;\n      if (abs(dx) > 5.95f) asp = mix(float3(0.85f, 0.85f, 0.90f), float3(0.90f, 0.12f, 0.18f), curb) * 0.55f;\n      col = mix(asp * ao, refl_col * ao, 0.34f + 0.38f * fres);\n    } else if (bm == 11) {\n      col = float3(0.08f, 0.82f, 1.0f) * (0.35f + 0.65f * ndl);\n    } else if (bm == 12) {\n      col = float3(0.95f, 0.14f, 0.48f) * (0.35f + 0.65f * ndl);\n    } else if (bm == 13) {\n      float strata = 0.70f + 0.30f * fbmRidged(float2(p.z * 0.12f, p.y * 0.25f));\n      float3 rock = float3(0.055f, 0.052f, 0.075f) * strata;\n      col = rock * (0.22f + 0.78f * ndl) + float3(0.55f, 0.18f, 0.16f) * fres * 0.35f;\n    } else if (bm == 14) {\n      float3 gc = float3(0.10f, 0.11f, 0.16f) * (0.35f + 0.65f * ndl);\n      if (p.y - trackY(p.z) > 5.5f) gc += float3(0.25f, 0.95f, 0.88f) * 0.75f;\n      col = gc;\n    } else if (bm == 1) {\n      float3 paint = is_ghost ? float3(0.12f, 0.88f, 1.0f) :\n                     (is_r1 ? float3(0.95f, 0.58f, 0.08f) :\n                     (is_r2 ? float3(0.52f, 0.18f, 0.92f) :\n                     (is_r3 ? float3(0.10f, 0.82f, 0.48f) : float3(0.84f, 0.06f, 0.18f))));\n      float spec = pow(max(dot(n, half_v), 0.0f), 64.0f);\n      float3 env = skyGradient(reflect(rd, n), pal, t_sec);\n      col = paint * (0.20f + 0.80f * ndl) + env * (0.20f + 0.60f * fres) + float3(1.0f, 0.92f, 0.85f) * spec * 1.1f;\n      if (is_ghost) col = mix(sky, col + float3(0.15f, 0.90f, 1.0f) * fres, 0.58f);\n    } else if (bm == 2) {\n      float3 env = skyGradient(reflect(rd, n), pal, t_sec);\n      col = mix(float3(0.025f, 0.03f, 0.05f), env * 1.15f, 0.45f + 0.52f * fres);\n    } else if (bm == 3) {\n      col = float3(0.04f, 0.042f, 0.055f) * (0.3f + 0.7f * ndl);\n    } else if (bm == 4) {\n      col = float3(0.028f, 0.028f, 0.032f) * (0.35f + 0.65f * ndl);\n    } else if (bm == 5) {\n      col = float3(0.45f, 0.48f, 0.56f) * (0.35f + 0.65f * ndl) + float3(0.35f) * fres;\n    } else if (bm == 6) {\n      col = float3(1.0f, 0.42f, 0.08f) * 1.45f;\n    } else if (bm == 7) {\n      col = is_ghost ? float3(0.20f, 0.95f, 1.0f) * 2.0f : float3(1.0f, 0.06f, 0.22f) * 2.4f;\n    } else if (bm == 8) {\n      col = float3(1.0f, 0.55f, 0.18f) * 1.8f;\n    }\n    float fog = 1.0f - exp(-t * t * 0.000085f);\n    col = mix(col, skyGradient(rd, pal, t_sec), clamp(fog, 0.0f, 0.80f));\n  }\n  float smoke1 = exp(-length((uv - float2(0.08f, -0.34f)) * float2(1.4f, 3.2f)) * 4.5f) * 0.28f;\n  float smoke2 = exp(-length((uv - float2(0.22f, -0.31f)) * float2(1.6f, 3.6f)) * 4.2f) * 0.22f;\n  col += float3(0.65f, 0.68f, 0.78f) * (smoke1 + smoke2);\n  col += float3(1.0f, 0.08f, 0.22f) * exp(-length(uv - float2(0.14f, -0.24f)) * 9.0f) * 0.20f;\n  float q_rib = exp(-abs(uv.y + 0.06f - 0.04f * sin(uv.x * 12.0f + t_sec * 4.0f)) * 42.0f) * smoothstep(0.35f, 0.02f, abs(uv.x + 0.10f));\n  col += float3(0.15f, 0.90f, 1.0f) * q_rib * 0.55f;\n  col = pow(acesFilm(col), float3(1.0f / 2.2f));\n  uint px = gid.x, py = gid.y;\n  bool in_hud_l = (px >= 28u && px < 420u && py >= 22u && py < 80u);\n  bool in_hud_r = (px >= w - 340u && px < w - 28u && py >= 22u && py < 80u);\n  if (in_hud_l || in_hud_r) {\n    col = mix(col, float3(0.025f, 0.035f, 0.065f), 0.78f);\n    if (in_hud_l && py >= 56u && py < 66u && px >= 44u && px < 404u) {\n      uint seg = (px - 44u) / 20u;\n      if ((px - 44u) % 20u < 14u) {\n        bool lit = seg < 15u;\n        col = lit ? (seg > 12u ? float3(1.0f, 0.22f, 0.38f) : float3(0.22f, 0.95f, 0.75f)) : float3(0.12f, 0.15f, 0.22f);\n      }\n    }\n  }\n  uint idx = (py * w + px) * 3u;\n  out_rgb[idx]      = uchar(clamp(col.x * 255.0f, 0.0f, 255.0f));\n  out_rgb[idx + 1u] = uchar(clamp(col.y * 255.0f, 0.0f, 255.0f));\n  out_rgb[idx + 2u] = uchar(clamp(col.z * 255.0f, 0.0f, 255.0f));\n}\n"
  let sh: i64 = gpu_shader_load(&msl, "phasedrift_ultra_native_kernel")
  if sh <= 0i64 || gpu_gfx_live_allocs() != 1i64 {
    return 11i32
  }
  let w: usize = 1280usize
  let h: usize = 720usize
  let rgb_bytes: usize = w * h * 3usize
  let n_cars: usize = 4usize
  let mut phys_10k_ms: f64 = 0.0f64
  let mut render_ms: f64 = 0.0f64
  let mut render_fps: f64 = 0.0f64
  let mut hero_kmh_out: f64 = 0.0f64
  let mut drift_score_out: f64 = 0.0f64
  let mut mean_luma: f64 = 0.0f64
  let mut fnv: u64 = 14695981039346656037u64
  let mut ppm_written: i64 = 0i64
  let mut err_code: i32 = 0i32
  region sim {
    // 4-car AI tandem state (0=Hero, 1..3=AI tandem rivals)
    let mut car_x = alloc<f64>(n_cars) in sim
    let mut car_y = alloc<f64>(n_cars) in sim
    let mut car_z = alloc<f64>(n_cars) in sim
    let mut car_yaw = alloc<f64>(n_cars) in sim
    let mut car_vx = alloc<f64>(n_cars) in sim
    let mut car_vy = alloc<f64>(n_cars) in sim
    let mut car_yr = alloc<f64>(n_cars) in sim
    let mut car_steer = alloc<f64>(n_cars) in sim
    let mut car_score = alloc<f64>(n_cars) in sim
    // 1. Timed 10,000-step Pacejka drift physics benchmark (all 4 tandem cars)
    for c in 0usize..n_cars {
      let z0: f64 = c as f64 * 12.0f64
      car_x[c] = track_x(z0)
      car_y[c] = track_y(z0)
      car_z[c] = z0
      car_yaw[c] = 0.0f64
      car_vx[c] = 44.0f64
      car_vy[c] = 0.0f64
      car_yr[c] = 0.0f64
      car_steer[c] = 0.0f64
      car_score[c] = 0.0f64
    }
    let t_p0: u64 = now_ns()
    for step in 0usize..2500usize {
      let ph: f64 = step as f64 * 0.016f64
      step_car_pacejka(car_x, car_y, car_z, car_yaw, car_vx, car_vy, car_yr, car_steer, car_score, 0usize, 1.6f64 * sin(ph * 1.2f64), 46.0f64, 1.18f64, 0.016f64)
      step_car_pacejka(car_x, car_y, car_z, car_yaw, car_vx, car_vy, car_yr, car_steer, car_score, 1usize, -2.1f64, 46.2f64, 1.16f64, 0.016f64)
      step_car_pacejka(car_x, car_y, car_z, car_yaw, car_vx, car_vy, car_yr, car_steer, car_score, 2usize, 2.2f64, 46.4f64, 1.17f64, 0.016f64)
      step_car_pacejka(car_x, car_y, car_z, car_yaw, car_vx, car_vy, car_yr, car_steer, car_score, 3usize, -1.2f64, 46.1f64, 1.15f64, 0.016f64)
    }
    let t_p1: u64 = now_ns()
    phys_10k_ms = (t_p1 - t_p0) as f64 / 1000000.0f64
    // Reset cars cleanly into tandem hero formation for live Metal PBR sequence
    let hz0: f64 = 48.0f64
    let r1z0: f64 = 62.5f64
    let r2z0: f64 = 73.5f64
    let r3z0: f64 = 84.5f64
    car_z[0usize] = hz0
    car_x[0usize] = track_x(hz0) + 0.8f64
    car_y[0usize] = track_y(hz0)
    car_yaw[0usize] = atan2(track_x(hz0 + 2.0f64) - track_x(hz0), 2.0f64) + 0.30f64
    car_vx[0usize] = 45.0f64
    car_vy[0usize] = 6.2f64
    car_yr[0usize] = 0.22f64
    car_steer[0usize] = -0.28f64
    car_score[0usize] = 12400.0f64
    car_z[1usize] = r1z0
    car_x[1usize] = track_x(r1z0) - 2.1f64
    car_y[1usize] = track_y(r1z0)
    car_yaw[1usize] = atan2(track_x(r1z0 + 2.0f64) - track_x(r1z0), 2.0f64) + 0.24f64
    car_vx[1usize] = 45.0f64
    car_vy[1usize] = 4.2f64
    car_yr[1usize] = 0.14f64
    car_steer[1usize] = -0.20f64
    car_score[1usize] = 9800.0f64
    car_z[2usize] = r2z0
    car_x[2usize] = track_x(r2z0) + 2.1f64
    car_y[2usize] = track_y(r2z0)
    car_yaw[2usize] = atan2(track_x(r2z0 + 2.0f64) - track_x(r2z0), 2.0f64) - 0.20f64
    car_vx[2usize] = 45.0f64
    car_vy[2usize] = -3.6f64
    car_yr[2usize] = -0.10f64
    car_steer[2usize] = 0.16f64
    car_score[2usize] = 9400.0f64
    car_z[3usize] = r3z0
    car_x[3usize] = track_x(r3z0) - 1.2f64
    car_y[3usize] = track_y(r3z0)
    car_yaw[3usize] = atan2(track_x(r3z0 + 2.0f64) - track_x(r3z0), 2.0f64) + 0.15f64
    car_vx[3usize] = 45.0f64
    car_vy[3usize] = 2.5f64
    car_yr[3usize] = 0.08f64
    car_steer[3usize] = -0.14f64
    car_score[3usize] = 9100.0f64
    let mut uniforms = alloc<f32>(32usize) in sim
    let mut digits_buf = alloc<u8>(16usize) in sim
    let mut out_rgb = alloc<u8>(rgb_bytes) in sim
    let warmup_frames: usize = 12usize
    let timed_frames: usize = 32usize
    let mut t_r0: u64 = 0u64
    for f in 0usize..warmup_frames + timed_frames {
      if f == warmup_frames {
        t_r0 = now_ns()
      }
      let t_sec: f64 = (f as f64 + 120.0f64) / 60.0f64
      step_car_pacejka(car_x, car_y, car_z, car_yaw, car_vx, car_vy, car_yr, car_steer, car_score, 0usize, 1.4f64 * sin(t_sec * 1.35f64), 46.0f64, 1.18f64, 0.0166667f64)
      step_car_pacejka(car_x, car_y, car_z, car_yaw, car_vx, car_vy, car_yr, car_steer, car_score, 1usize, -2.0f64, 46.1f64, 1.16f64, 0.0166667f64)
      step_car_pacejka(car_x, car_y, car_z, car_yaw, car_vx, car_vy, car_yr, car_steer, car_score, 2usize, 2.0f64, 46.2f64, 1.17f64, 0.0166667f64)
      step_car_pacejka(car_x, car_y, car_z, car_yaw, car_vx, car_vy, car_yr, car_steer, car_score, 3usize, -1.2f64, 46.0f64, 1.15f64, 0.0166667f64)
      // Feed 100% live Pacejka-integrated 4-car tandem state directly into Metal PBR uniforms
      let hz: f64 = car_z[0usize]
      let hx: f64 = car_x[0usize]
      let hy: f64 = car_y[0usize]
      let rdx: f64 = track_x(hz + 1.5f64) - track_x(hz)
      let ryaw: f64 = atan2(rdx, 1.5f64)
      let hero_slip: f64 = atan2(car_vy[0usize], car_vx[0usize])
      let hyaw: f64 = -car_yaw[0usize]
      let hsteer: f64 = -car_steer[0usize]
      let cam_heading: f64 = ryaw * 0.65f64 + 0.06f64
      let cam_roll: f64 = clamp_f64(-hero_slip * 0.14f64, -0.05f64, 0.05f64)
      let cam_x: f64 = hx - 7.4f64 * sin(cam_heading) - 0.35f64
      let cam_y: f64 = hy + 2.48f64
      let cam_z: f64 = hz - 7.4f64 * cos(cam_heading)
      // Quantum Ghost Twin: phase-warping optimal racing line ahead of Hero
      let gz: f64 = hz + 7.2f64 + 2.4f64 * sin(t_sec * 0.85f64)
      let gx: f64 = track_x(gz) + 2.1f64 * cos(t_sec * 0.7f64)
      let gy: f64 = track_y(gz)
      let gyaw: f64 = -atan2(track_x(gz + 1.5f64) - track_x(gz), 1.5f64) + 0.18f64
      let r1x: f64 = car_x[1usize]
      let r1y: f64 = car_y[1usize]
      let r1z: f64 = car_z[1usize]
      let r1yaw: f64 = -car_yaw[1usize]
      let r2x: f64 = car_x[2usize]
      let r2y: f64 = car_y[2usize]
      let r2z: f64 = car_z[2usize]
      let r2yaw: f64 = -car_yaw[2usize]
      let r3x: f64 = car_x[3usize]
      let r3y: f64 = car_y[3usize]
      let r3z: f64 = car_z[3usize]
      let r3yaw: f64 = -car_yaw[3usize]
      uniforms[0usize] = t_sec as f32
      uniforms[1usize] = 0.0f32
      uniforms[2usize] = cam_x as f32
      uniforms[3usize] = cam_y as f32
      uniforms[4usize] = cam_z as f32
      uniforms[5usize] = -cam_heading as f32
      uniforms[6usize] = cam_roll as f32
      uniforms[7usize] = hx as f32
      uniforms[8usize] = hy as f32
      uniforms[9usize] = hz as f32
      uniforms[10usize] = hyaw as f32
      uniforms[11usize] = hsteer as f32
      uniforms[12usize] = gx as f32
      uniforms[13usize] = gy as f32
      uniforms[14usize] = gz as f32
      uniforms[15usize] = gyaw as f32
      uniforms[16usize] = r1x as f32
      uniforms[17usize] = r1y as f32
      uniforms[18usize] = r1z as f32
      uniforms[19usize] = r1yaw as f32
      uniforms[20usize] = r2x as f32
      uniforms[21usize] = r2y as f32
      uniforms[22usize] = r2z as f32
      uniforms[23usize] = r2yaw as f32
      uniforms[24usize] = r3x as f32
      uniforms[25usize] = r3y as f32
      uniforms[26usize] = r3z as f32
      uniforms[27usize] = r3yaw as f32
      uniforms[28usize] = (car_vx[0usize] * 3.6f64) as f32
      uniforms[29usize] = (abs(hero_slip) * 57.29578f64) as f32
      uniforms[30usize] = car_score[0usize] as f32
      uniforms[31usize] = (t_sec * 0.65f64) as f32
      if gpu_dispatch_rgb(sh, uniforms, out_rgb, w, h) != 0i32 {
        err_code = 21i32
        break
      }
    }
    let t_r1: u64 = now_ns()
    if err_code == 0i32 {
      render_ms = (t_r1 - t_r0) as f64 / (timed_frames as f64 * 1000000.0f64)
      render_fps = 1000.0f64 / render_ms
      hero_kmh_out = car_vx[0usize] * 3.6f64
      drift_score_out = car_score[0usize]
      // Pure-Phase bitmap HUD text stamped into the Metal PBR dark-glass HUD panels
      let mut lbl = alloc<u8>(32usize) in sim
      // "KMH:"
      lbl[0usize] = 75u8
      lbl[1usize] = 77u8
      lbl[2usize] = 72u8
      lbl[3usize] = 58u8
      draw_bytes(out_rgb, w, h, 44usize, 32usize, lbl, 4usize, 2usize, 220u8, 245u8, 255u8)
      let _dk: usize = draw_uint(out_rgb, w, h, 96usize, 32usize, hero_kmh_out as usize, digits_buf, 2usize, 255u8, 235u8, 120u8)
      // "DRIFT:"
      lbl[0usize] = 68u8
      lbl[1usize] = 82u8
      lbl[2usize] = 73u8
      lbl[3usize] = 70u8
      lbl[4usize] = 84u8
      lbl[5usize] = 58u8
      draw_bytes(out_rgb, w, h, 178usize, 32usize, lbl, 6usize, 2usize, 220u8, 245u8, 255u8)
      let _ds: usize = draw_uint(out_rgb, w, h, 254usize, 32usize, drift_score_out as usize, digits_buf, 2usize, 110u8, 255u8, 210u8)
      // Right HUD: "M5 METAL:" + FPS + "FPS"
      lbl[0usize] = 77u8
      lbl[1usize] = 53u8
      lbl[2usize] = 32u8
      lbl[3usize] = 77u8
      lbl[4usize] = 69u8
      lbl[5usize] = 84u8
      lbl[6usize] = 65u8
      lbl[7usize] = 76u8
      lbl[8usize] = 58u8
      draw_bytes(out_rgb, w, h, w - 322usize, 32usize, lbl, 9usize, 2usize, 95u8, 255u8, 215u8)
      let nfps: usize = draw_uint(out_rgb, w, h, w - 210usize, 32usize, render_fps as usize, digits_buf, 2usize, 255u8, 255u8, 255u8)
      lbl[0usize] = 32u8
      lbl[1usize] = 70u8
      lbl[2usize] = 80u8
      lbl[3usize] = 83u8
      draw_bytes(out_rgb, w, h, w - 210usize + nfps * 12usize, 32usize, lbl, 4usize, 2usize, 95u8, 255u8, 215u8)
      // Second line right HUD: "PURE .PH 4-CAR"
      lbl[0usize] = 80u8
      lbl[1usize] = 85u8
      lbl[2usize] = 82u8
      lbl[3usize] = 69u8
      lbl[4usize] = 32u8
      lbl[5usize] = 46u8
      lbl[6usize] = 80u8
      lbl[7usize] = 72u8
      lbl[8usize] = 32u8
      lbl[9usize] = 52u8
      lbl[10usize] = 45u8
      lbl[11usize] = 67u8
      lbl[12usize] = 65u8
      lbl[13usize] = 82u8
      draw_bytes(out_rgb, w, h, w - 322usize, 56usize, lbl, 14usize, 2usize, 130u8, 220u8, 255u8)
      // Compute pixel statistics & deterministic FNV-1a checksum
      let mut luma_sum: u64 = 0u64
      let mut min_v: u8 = 255u8
      let mut max_v: u8 = 0u8
      for i in 0usize..rgb_bytes {
        let b: u8 = out_rgb[i]
        luma_sum = luma_sum + b as u64
        if b < min_v {
          min_v = b
        }
        if b > max_v {
          max_v = b
        }
        fnv = wrapping_mul(fnv ^ b as u64, 1099511628211u64)
      }
      mean_luma = luma_sum as f64 / rgb_bytes as f64
      if !(max_v > min_v + 100u8) || !(mean_luma > 15.0f64) {
        err_code = 22i32
      } else {
        // Pack complete P6 PPM (16-byte header + 1280*720*3 RGB) & write via native `write_bytes`
        let ppm_real_bytes: usize = 16usize + rgb_bytes
        let mut ppm_out = alloc<u8>(ppm_real_bytes) in sim
        ppm_out[0usize] = 80u8
        ppm_out[1usize] = 54u8
        ppm_out[2usize] = 10u8
        ppm_out[3usize] = 49u8
        ppm_out[4usize] = 50u8
        ppm_out[5usize] = 56u8
        ppm_out[6usize] = 48u8
        ppm_out[7usize] = 32u8
        ppm_out[8usize] = 55u8
        ppm_out[9usize] = 50u8
        ppm_out[10usize] = 48u8
        ppm_out[11usize] = 10u8
        ppm_out[12usize] = 50u8
        ppm_out[13usize] = 53u8
        ppm_out[14usize] = 53u8
        ppm_out[15usize] = 10u8
        for i in 0usize..rgb_bytes {
          ppm_out[16usize + i] = out_rgb[i]
        }
        ppm_written = write_bytes("demos/10_phasedrift_3d/renders/phasedrift_ultra_native.ppm", ppm_out)
        if ppm_written != ppm_real_bytes as i64 {
          err_code = 23i32
        }
      }
    }
  }
  gpu_shader_free(sh)
  if err_code != 0i32 {
    return err_code
  }
  let bn_live: i64 = bitnet_live_allocs()
  let mpo_live: i64 = mpo_live_allocs()
  let gfx_live: i64 = gpu_gfx_live_allocs()
  print_str("[Pacejka 4-Car AI Tandem + Quantum Ghost Physics]")
  print_str("  pacejka_10k_steps_ms:")
  print_f64(phys_10k_ms)
  print_str("  hero_kmh:")
  print_f64(hero_kmh_out)
  print_str("  hero_drift_score:")
  print_f64(drift_score_out)
  print_str("[Native Metal PBR 1280x720 (gpu_shader_load + gpu_dispatch_rgb)]")
  print_str("  metal_pbr_ms_per_frame:")
  print_f64(render_ms)
  print_str("  metal_pbr_fps:")
  print_f64(render_fps)
  print_str("  mean_rgb:")
  print_f64(mean_luma)
  print_str("  frame_fnv64_lo:")
  print_i64((fnv & 2147483647u64) as i64)
  print_str("  ppm_bytes_written:")
  print_i64(ppm_written)
  print_str("[Zero-Leak Gate]")
  print_str("  bitnet_live_allocs:")
  print_i64(bn_live)
  print_str("  mpo_live_allocs:")
  print_i64(mpo_live)
  print_str("  gpu_gfx_live_allocs:")
  print_i64(gfx_live)
  if bn_live != 0i64 || mpo_live != 0i64 || gfx_live != 0i64 {
    return 99i32
  }
  print_str("PASS: PhaseDrift 3D ULTRA 100% Pure Native .ph Metal PBR Complete (0 leaks)!")
  0i32
}
