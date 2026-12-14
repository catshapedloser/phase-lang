// Phase v2.8 Demo 13 — Hot-Swappable World Plugin V3: Neon Cyan/Magenta Quantum Warp Tunnel +
// Superposed Boost Trails Physics
//
// 100% Pure Native `.ph` (ZERO `extern "C"`).
// Compiled with `phasec build --dylib --opt-level 3`.
// Identical `soa table DriftWorld` ABI layout -> live < 1 ms hot-swap preserving 100% of
// car kinematics and cold state while engaging high-speed quantum warp overdrive!
const PHASE_PLUGIN_VERSION: u32 = 3u32;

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

fn pacejka_quantum_lat(slip: f64, fz: f64, mu: f64) -> f64 {
  let b: f64 = 11.4f64
  let c: f64 = 1.70f64
  let e: f64 = -0.40f64
  let ba: f64 = b * slip
  let phi: f64 = ba - e * (ba - atan(ba))
  mu * fz * sin(c * atan(phi))
}

fn phase_plugin_step(w: &mut DriftWorld, dt: f32, frame: u64) {
  let dt64: f64 = dt as f64
  let t_sec: f64 = frame as f64 * dt64
  // High-downforce quantum warp boost preset (~235+ km/h overdrive with superposed trails!)
  let base_mu: f64 = 1.38f64
  let warp_osc: f64 = 0.025f64 * sin(t_sec * 3.2f64)
  let hero_z_ref: f64 = w.pz[0usize] as f64
  for idx in 0usize..w.len {
    let x: f64 = w.px[idx] as f64
    let z: f64 = w.pz[idx] as f64
    let yaw: f64 = w.yaw[idx] as f64
    let vx: f64 = w.vx[idx] as f64
    let vy: f64 = w.vy[idx] as f64
    let yr: f64 = w.yr[idx] as f64
    let lane_off: f64 = if idx == 0usize {
      1.75f64 * sin(t_sec * 1.85f64)
    } else if idx == 1usize {
      -2.15f64
    } else if idx == 2usize {
      2.20f64
    } else {
      -1.15f64
    }
    let lead_gap: f64 = if idx == 1usize {
      13.0f64
    } else if idx == 2usize {
      22.5f64
    } else {
      32.5f64
    }
    let target_speed: f64 = if idx == 0usize {
      65.5f64 + 2.5f64 * sin(t_sec * 2.1f64)
    } else {
      clamp_f64(65.5f64 + (hero_z_ref + lead_gap - z) * 1.15f64, 48.0f64, 72.0f64)
    }
    let mu: f64 = if idx == 0usize {
      base_mu
    } else {
      base_mu - 0.04f64
    }
    let look_z: f64 = z + 10.0f64
    let target_x: f64 = track_x(look_z) + lane_off
    let road_dx: f64 = track_x(z + 2.0f64) - track_x(z)
    let road_yaw: f64 = atan2(road_dx, 2.0f64)
    let lat_err: f64 = target_x - x
    let desired_yaw: f64 = road_yaw + clamp_f64(lat_err * 0.072f64, -0.56f64, 0.56f64)
    let yaw_err: f64 = desired_yaw - yaw
    let steer_cmd: f64 = clamp_f64(yaw_err * 1.24f64 - yr * 0.26f64, -0.62f64, 0.62f64)
    let v_long: f64 = if vx > 10.0f64 {
      vx
    } else {
      10.0f64
    }
    let lf: f64 = 1.34f64
    let lr: f64 = 1.32f64
    let mass: f64 = 1280.0f64
    let iz: f64 = 2150.0f64
    let alpha_f: f64 = steer_cmd - atan2(vy + lf * yr, v_long)
    let alpha_r: f64 = -atan2(vy - lr * yr, v_long)
    let throttle_acc: f64 = clamp_f64((target_speed - vx) * 3.1f64, -7.5f64, 14.5f64)
    let wt_shift: f64 = clamp_f64(throttle_acc * 125.0f64, -1800.0f64, 1800.0f64)
    let fz_f: f64 = mass * 4.905f64 - wt_shift
    let fz_r: f64 = mass * 4.905f64 + wt_shift
    let fy_f: f64 = pacejka_quantum_lat(alpha_f, fz_f, mu)
    let fy_r: f64 = pacejka_quantum_lat(alpha_r, fz_r, mu * 0.86f64)
    let ax: f64 = throttle_acc - 0.00040f64 * vx * vx + vy * yr * 0.22f64
    let ay: f64 = (fy_f * cos(steer_cmd) + fy_r) / mass - vx * yr
    let yaw_acc: f64 = (lf * fy_f * cos(steer_cmd) - lr * fy_r) / iz
    let nx_v: f64 = clamp_f64(vx + ax * dt64, 28.0f64, 72.0f64)
    let ny_v: f64 = clamp_f64(vy + ay * dt64, -20.0f64, 20.0f64)
    let n_yr: f64 = clamp_f64(yr + yaw_acc * dt64, -2.6f64, 2.6f64)
    let n_yaw: f64 = yaw + n_yr * dt64
    let wx: f64 = nx_v * sin(n_yaw) + ny_v * cos(n_yaw)
    let wz: f64 = nx_v * cos(n_yaw) - ny_v * sin(n_yaw)
    let adv_z: f64 = if wz > 18.0f64 {
      wz
    } else {
      18.0f64
    }
    let new_z: f64 = z + adv_z * dt64
    let center_x: f64 = track_x(new_z)
    let new_x: f64 = clamp_f64(x + wx * dt64, center_x - 2.75f64, center_x + 2.75f64)
    let slip_abs: f64 = abs(atan2(ny_v, nx_v))
    w.px[idx] = new_x as f32
    w.py[idx] = track_y(new_z) as f32
    w.pz[idx] = new_z as f32
    w.yaw[idx] = n_yaw as f32
    w.vx[idx] = nx_v as f32
    w.vy[idx] = ny_v as f32
    w.yr[idx] = n_yr as f32
    w.steer[idx] = steer_cmd as f32
    w.drift_score[idx] = (w.drift_score[idx] as f64 + slip_abs * nx_v * 38.0f64 * dt64) as f32
    w.boost[idx] = clamp_f64(w.boost[idx] as f64 * 0.88f64 + 1.0f64 * 0.12f64, 0.0f64, 1.0f64) as f32
    // Live Neon Cyan/Magenta Quantum Warp Tunnel lighting & shader preset (deep obsidian void)
    w.grip_mu[idx] = base_mu as f32
    w.world_mode[idx] = 2.0f32
    w.sky_zen_r[idx] = 0.005f32
    w.sky_zen_g[idx] = 0.003f32
    w.sky_zen_b[idx] = 0.022f32
    w.sky_hor_r[idx] = (0.095f64 + warp_osc) as f32
    w.sky_hor_g[idx] = 0.014f32
    w.sky_hor_b[idx] = 0.165f32
    w.road_gloss[idx] = 0.84f32
    w.accent_r[idx] = 0.06f32
    w.accent_g[idx] = 0.96f32
    w.accent_b[idx] = 1.00f32
    w.trail_glow[idx] = 1.00f32
    w.warp_phase[idx] = (t_sec * 2.6f64) as f32
  }
}
