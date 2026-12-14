// Demo 12: Differentiable 3D Pacejka Drift Physics (manual backward_pacejka_200) + O(1) Region-Snapshot Quantum Timeline MCTS
// 100% Pure Native Phase (.ph) — ZERO extern "C", ZERO per-step heap allocs, < 128 MB RSS
fn abs_f64(x: f64) -> f64 {
  if x < 0.0f64 {
    0.0f64 - x
  } else {
    x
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

// Smooth rational atan approximation with exact analytic derivative
fn atan_approx(x: f64) -> f64 {
  let ax = abs_f64(x)
  if ax <= 1.0f64 {
    let x2 = x * x
    x * (1.0f64 + 0.28f64 * x2) / (1.0f64 + 0.613f64 * x2)
  } else {
    let inv = 1.0f64 / x
    let i2 = inv * inv
    let base = inv * (1.0f64 + 0.28f64 * i2) / (1.0f64 + 0.613f64 * i2)
    if x > 0.0f64 {
      1.5707963267948966f64 - base
    } else {
      -1.5707963267948966f64 - base
    }
  }
}

fn datan_approx(x: f64) -> f64 {
  let ax = abs_f64(x)
  if ax <= 1.0f64 {
    let x2 = x * x
    let num = (1.0f64 + 0.84f64 * x2) * (1.0f64 + 0.613f64 * x2) - x * (1.0f64 + 0.28f64 * x2) * (1.226f64 * x)
    let den = 1.0f64 + 0.613f64 * x2
    num / (den * den)
  } else {
    let inv = 1.0f64 / x
    let i2 = inv * inv
    let num = (1.0f64 + 0.84f64 * i2) * (1.0f64 + 0.613f64 * i2) - inv * (1.0f64 + 0.28f64 * i2) * (1.226f64 * inv)
    let den = 1.0f64 + 0.613f64 * i2
    let dbase = num / (den * den)
    dbase * (inv * inv)
  }
}

fn target_x(t: usize) -> f64 {
  let s = t as f64 * 0.016f64
  18.0f64 * sin(0.45f64 * s) + 22.0f64 * s
}

fn target_y(t: usize) -> f64 {
  let s = t as f64 * 0.016f64
  24.0f64 * (1.0f64 - cos(0.45f64 * s))
}

fn target_yaw(t: usize) -> f64 {
  let s = t as f64 * 0.016f64
  0.42f64 * sin(0.45f64 * s)
}

// Trace layout in flat `tr` buffer (stride 201 * 13 = 2613 f64s):
// 0:px, 1:py, 2:yaw, 3:vx, 4:vy, 5:r, 6:roll_wt, 7:pitch_wt, 8:steer,
// 9:alpha_f, 10:alpha_r, 11:fy_f, 12:fy_r
// `metrics[0]=loss, metrics[1]=drift_score, metrics[2]=smoothness`
fn forward_pacejka_200(theta: &[f64], tr: &mut [f64], metrics: &mut [f64]) -> f64 {
  let dt = 0.016f64
  let b_lat = theta[0]
  let c_lat = theta[1]
  let k_wt = theta[2]
  let k_cs = theta[3]
  let k_damp = theta[4]
  let k_thr = theta[5]
  let s0 = 201usize
  tr[0 * s0 + 0] = 0.0f64
  tr[1 * s0 + 0] = 0.0f64
  tr[2 * s0 + 0] = 0.25f64
  tr[3 * s0 + 0] = 24.0f64
  tr[4 * s0 + 0] = 5.5f64
  tr[5 * s0 + 0] = 0.35f64
  tr[6 * s0 + 0] = 0.0f64
  tr[7 * s0 + 0] = 0.0f64
  tr[8 * s0 + 0] = -0.15f64
  let mut loss = 0.0f64
  let mut score_sum = 0.0f64
  let mut smooth_sum = 0.0f64
  for t in 0..200 {
    let px = tr[0 * s0 + t]
    let py = tr[1 * s0 + t]
    let yaw = tr[2 * s0 + t]
    let vx = tr[3 * s0 + t]
    let vy = tr[4 * s0 + t]
    let r = tr[5 * s0 + t]
    let rwt = tr[6 * s0 + t]
    let pwt = tr[7 * s0 + t]
    let prev_st = tr[8 * s0 + t]
    let tyaw = target_yaw(t)
    let st_raw = k_cs * (tyaw - yaw) - k_damp * r + 0.18f64 * (vy / (vx + 4.0f64))
    tr[8 * s0 + t + 1] = st_raw
    let inv_v = 1.0f64 / (vx + 2.0f64)
    let af = st_raw - (vy + 1.3f64 * r) * inv_v
    let ar = 0.0f64 - (vy - 1.3f64 * r) * inv_v
    tr[9 * s0 + t] = af
    tr[10 * s0 + t] = ar
    let fz_f = 1.0f64 - k_wt * pwt - 0.5f64 * k_wt * rwt
    let fz_r = 1.0f64 + k_wt * pwt + 0.5f64 * k_wt * rwt
    let fy_f = 9.5f64 * fz_f * sin(c_lat * atan_approx(b_lat * af))
    let fy_r = 8.2f64 * fz_r * sin(c_lat * atan_approx(b_lat * ar))
    tr[11 * s0 + t] = fy_f
    tr[12 * s0 + t] = fy_r
    let ax = k_thr * 6.5f64 - 0.02f64 * vx - 0.12f64 * fy_f * st_raw
    let ay = (fy_f + fy_r) * 0.45f64
    let r_dot = (1.3f64 * fy_f - 1.3f64 * fy_r) * 0.38f64
    let cy = cos(yaw)
    let sy = sin(yaw)
    let px1 = px + dt * (vx * cy - vy * sy)
    let py1 = py + dt * (vx * sy + vy * cy)
    let yaw1 = yaw + dt * r
    let vx1 = vx + dt * (ax + vy * r)
    let vy1 = vy + dt * (ay - vx * r)
    let r1 = r + dt * r_dot
    let rwt1 = rwt + dt * (0.25f64 * ay - 2.5f64 * rwt)
    let pwt1 = pwt + dt * (0.20f64 * ax - 2.5f64 * pwt)
    tr[0 * s0 + t + 1] = px1
    tr[1 * s0 + t + 1] = py1
    tr[2 * s0 + t + 1] = yaw1
    tr[3 * s0 + t + 1] = vx1
    tr[4 * s0 + t + 1] = vy1
    tr[5 * s0 + t + 1] = r1
    tr[6 * s0 + t + 1] = rwt1
    tr[7 * s0 + t + 1] = pwt1
    let dx_err = px1 - target_x(t + 1)
    let dy_err = py1 - target_y(t + 1)
    let slip = vy * inv_v
    let s_err = slip - 0.40f64
    let dst = st_raw - prev_st
    let drw = rwt1 - rwt
    let v_err = vx1 - 28.0f64
    let step_loss = 0.008f64 * (dx_err * dx_err + dy_err * dy_err) + 1.8f64 * (s_err * s_err) + 0.02f64 * (v_err * v_err) + 1.5f64 * (dst * dst) + 0.25f64 * (drw * drw)
    loss += step_loss
    let abs_slip = abs_f64(slip)
    let line_pen = 0.005f64 * (dx_err * dx_err + dy_err * dy_err)
    score_sum += abs_slip * vx1 * 0.8f64 - line_pen
    smooth_sum += dst * dst;
  }
  metrics[0] = loss / 200.0f64
  metrics[1] = score_sum / 200.0f64
  metrics[2] = smooth_sum / 200.0f64
  metrics[0]
}

// Exact reverse-mode autodiff through all 200 Pacejka steps
fn backward_pacejka_200(theta: &[f64], tr: &[f64], grad: &mut [f64]) {
  let dt = 0.016f64
  let b_lat = theta[0]
  let c_lat = theta[1]
  let k_wt = theta[2]
  let k_cs = theta[3]
  let k_damp = theta[4]
  for i in 0..6 {
    grad[i] = 0.0f64;
  }
  let mut d_px = 0.0f64
  let mut d_py = 0.0f64
  let mut d_yaw = 0.0f64
  let mut d_vx = 0.0f64
  let mut d_vy = 0.0f64
  let mut d_r = 0.0f64
  let mut d_rwt = 0.0f64
  let mut d_pwt = 0.0f64
  let mut d_prev_st = 0.0f64
  let inv_n = 1.0f64 / 200.0f64
  let s0 = 201usize
  let mut rev = 0usize
  while rev < 200 {
    let t = 199 - rev
    let yaw = tr[2 * s0 + t]
    let vx = tr[3 * s0 + t]
    let vy = tr[4 * s0 + t]
    let r = tr[5 * s0 + t]
    let rwt = tr[6 * s0 + t]
    let pwt = tr[7 * s0 + t]
    let prev_st = tr[8 * s0 + t]
    let st_raw = tr[8 * s0 + t + 1]
    let inv_v = 1.0f64 / (vx + 2.0f64)
    let af = tr[9 * s0 + t]
    let ar = tr[10 * s0 + t]
    let fy_f = tr[11 * s0 + t]
    let dx_err = tr[0 * s0 + t + 1] - target_x(t + 1)
    let dy_err = tr[1 * s0 + t + 1] - target_y(t + 1)
    let slip = vy * inv_v
    let s_err = slip - 0.40f64
    let dst = st_raw - prev_st
    let drw = tr[6 * s0 + t + 1] - rwt
    let d_px1 = d_px + inv_n * 0.016f64 * dx_err
    let d_py1 = d_py + inv_n * 0.016f64 * dy_err
    let d_vx1 = d_vx + inv_n * 0.04f64 * (tr[3 * s0 + t + 1] - 28.0f64)
    let d_rwt1 = d_rwt + inv_n * 0.50f64 * drw
    let mut d_rwt_here = -inv_n * 0.50f64 * drw
    let d_slip = inv_n * 3.6f64 * s_err
    let mut d_vy_here = d_slip * inv_v
    let mut d_vx_here = d_slip * (-vy * inv_v * inv_v)
    let d_dst = inv_n * 3.0f64 * dst
    let mut d_st_raw = d_prev_st + d_dst
    let d_prev_st_next = -d_dst
    let cy = cos(yaw)
    let sy = sin(yaw)
    d_px = d_px1
    d_py = d_py1
    d_vx_here += d_px1 * dt * cy + d_py1 * dt * sy
    d_vy_here += d_px1 * dt * -sy + d_py1 * dt * cy
    let mut d_yaw_here = d_px1 * dt * (-vx * sy - vy * cy) + d_py1 * dt * (vx * cy - vy * sy) + d_yaw
    let mut d_r_here = d_yaw * dt + d_r
    d_vx_here += d_vx1
    d_vy_here += d_vy
    let d_ax = d_vx1 * dt + d_pwt * dt * 0.20f64
    let d_ay = d_vy * dt + d_rwt1 * dt * 0.25f64
    let d_r_dot = d_r * dt
    d_vy_here += d_vx1 * dt * r
    d_r_here += d_vx1 * dt * vy
    d_vx_here += d_vy * dt * -r
    d_r_here += d_vy * dt * -vx
    d_rwt_here += d_rwt1 * (1.0f64 - 2.5f64 * dt)
    let mut d_pwt_here = d_pwt * (1.0f64 - 2.5f64 * dt)
    grad[5] += d_ax * 6.5f64
    d_vx_here += d_ax * -0.02f64
    d_st_raw += d_ax * (-0.12f64 * fy_f)
    let d_fy_f = d_ax * (-0.12f64 * st_raw) + d_ay * 0.45f64 + d_r_dot * (1.3f64 * 0.38f64)
    let d_fy_r = d_ay * 0.45f64 - d_r_dot * (1.3f64 * 0.38f64)
    let fz_f = 1.0f64 - k_wt * pwt - 0.5f64 * k_wt * rwt
    let fz_r = 1.0f64 + k_wt * pwt + 0.5f64 * k_wt * rwt
    let u_f = b_lat * af
    let u_r = b_lat * ar
    let at_f = atan_approx(u_f)
    let at_r = atan_approx(u_r)
    let sin_f = sin(c_lat * at_f)
    let cos_f = cos(c_lat * at_f)
    let sin_r = sin(c_lat * at_r)
    let cos_r = cos(c_lat * at_r)
    let d_fz_f = d_fy_f * 9.5f64 * sin_f
    let d_fz_r = d_fy_r * 8.2f64 * sin_r
    grad[2] += d_fz_f * (-pwt - 0.5f64 * rwt) + d_fz_r * (pwt + 0.5f64 * rwt)
    d_pwt_here += (d_fz_r - d_fz_f) * k_wt
    d_rwt_here += (d_fz_r - d_fz_f) * (0.5f64 * k_wt)
    let d_arg_f = d_fy_f * 9.5f64 * fz_f * cos_f
    let d_arg_r = d_fy_r * 8.2f64 * fz_r * cos_r
    grad[1] += d_arg_f * at_f + d_arg_r * at_r
    let d_u_f = d_arg_f * c_lat * datan_approx(u_f)
    let d_u_r = d_arg_r * c_lat * datan_approx(u_r)
    grad[0] += d_u_f * af + d_u_r * ar
    let d_af = d_u_f * b_lat
    let d_ar = d_u_r * b_lat
    d_st_raw += d_af
    d_vy_here += (d_af + d_ar) * -inv_v
    d_r_here += (d_af * -1.3f64 + d_ar * 1.3f64) * inv_v
    d_vx_here += (d_af * (vy + 1.3f64 * r) + d_ar * (vy - 1.3f64 * r)) * (inv_v * inv_v)
    let tyaw = target_yaw(t)
    grad[3] += d_st_raw * (tyaw - yaw)
    d_yaw_here += d_st_raw * -k_cs
    grad[4] += d_st_raw * -r
    d_r_here += d_st_raw * -k_damp
    let inv_v4 = 1.0f64 / (vx + 4.0f64)
    d_vy_here += d_st_raw * 0.18f64 * inv_v4
    d_vx_here += d_st_raw * 0.18f64 * (-vy * inv_v4 * inv_v4)
    d_yaw = d_yaw_here
    d_vx = d_vx_here
    d_vy = d_vy_here
    d_r = d_r_here
    d_rwt = d_rwt_here
    d_pwt = d_pwt_here
    d_prev_st = d_prev_st_next
    rev += 1;
  }
}

// O(1) contiguous region-allocated snapshot ring (16 branches * 10 f64 state fields = 160 f64s)
fn step_quantum_branch(ring: &mut [f64], b: usize, theta: &[f64], t_idx: usize, steer_bias: f64, thr_bias: f64) {
  let dt = 0.016f64
  let off = b * 10
  let b_lat = theta[0]
  let c_lat = theta[1]
  let k_wt = theta[2]
  let k_cs = theta[3]
  let k_damp = theta[4]
  let k_thr = theta[5] + thr_bias
  let px = ring[off + 0]
  let py = ring[off + 1]
  let yaw = ring[off + 2]
  let vx = ring[off + 3]
  let vy = ring[off + 4]
  let r = ring[off + 5]
  let rwt = ring[off + 6]
  let pwt = ring[off + 7]
  let tyaw = target_yaw(t_idx)
  let st_raw = k_cs * (tyaw - yaw) - k_damp * r + 0.18f64 * (vy / (vx + 4.0f64)) + steer_bias
  let inv_v = 1.0f64 / (vx + 2.0f64)
  let af = st_raw - (vy + 1.3f64 * r) * inv_v
  let ar = -(vy - 1.3f64 * r) * inv_v
  let fz_f = 1.0f64 - k_wt * pwt - 0.5f64 * k_wt * rwt
  let fz_r = 1.0f64 + k_wt * pwt + 0.5f64 * k_wt * rwt
  let fy_f = 9.5f64 * fz_f * sin(c_lat * atan_approx(b_lat * af))
  let fy_r = 8.2f64 * fz_r * sin(c_lat * atan_approx(b_lat * ar))
  let ax = k_thr * 6.5f64 - 0.02f64 * vx - 0.12f64 * fy_f * st_raw
  let ay = (fy_f + fy_r) * 0.45f64
  let r_dot = (1.3f64 * fy_f - 1.3f64 * fy_r) * 0.38f64
  let cy = cos(yaw)
  let sy = sin(yaw)
  let px1 = px + dt * (vx * cy - vy * sy)
  let py1 = py + dt * (vx * sy + vy * cy)
  ring[off + 0] = px1
  ring[off + 1] = py1
  ring[off + 2] = yaw + dt * r
  ring[off + 3] = vx + dt * (ax + vy * r)
  ring[off + 4] = vy + dt * (ay - vx * r)
  ring[off + 5] = r + dt * r_dot
  ring[off + 6] = rwt + dt * (0.25f64 * ay - 2.5f64 * rwt)
  ring[off + 7] = pwt + dt * (0.20f64 * ax - 2.5f64 * pwt)
  ring[off + 8] = st_raw
  let dx_err = px1 - target_x(t_idx + 1)
  let dy_err = py1 - target_y(t_idx + 1)
  let slip = abs_f64(vy * inv_v)
  let dist_sq = dx_err * dx_err + dy_err * dy_err
  let apex_bonus = if dist_sq < 6.0f64 {
    2.5f64
  } else {
    0.0f64
  }
  ring[off + 9] += slip * ring[off + 3] * 0.85f64 + apex_bonus - 0.04f64 * dist_sq;
}

fn main() -> i32 {
  print_str("=== PhaseDrift Demo 12: Differentiable Pacejka + O(1) Region-Snapshot Quantum MCTS ===")
  print_str("\n")
  let mut exit_code: i32 = 0
  region qd {
    let mut theta = alloc<f64>(6) in qd
    theta[0] = 5.20f64
    theta[1] = 1.35f64
    theta[2] = 0.14f64
    theta[3] = 0.55f64
    theta[4] = 0.18f64
    theta[5] = 0.36f64
    let mut tr = alloc<f64>(2613) in qd
    let mut metrics = alloc<f64>(3) in qd
    let mut grad = alloc<f64>(6) in qd
    let mut m = alloc<f64>(6) in qd
    let mut v = alloc<f64>(6) in qd
    for i in 0..6 {
      m[i] = 0.0f64
      v[i] = 0.0f64
    }
    // 1. Central Finite-Difference Gradient Check across all 6 Pacejka/control parameters
    let _loss0 = forward_pacejka_200(theta, tr, metrics)
    backward_pacejka_200(theta, tr, grad)
    let eps = 1.0e-6f64
    let mut max_rel_err = 0.0f64
    for i in 0..6 {
      let orig = theta[i]
      theta[i] = orig + eps
      let lp = forward_pacejka_200(theta, tr, metrics)
      theta[i] = orig - eps
      let lm = forward_pacejka_200(theta, tr, metrics)
      theta[i] = orig
      let fd = (lp - lm) / (2.0f64 * eps)
      let ag = grad[i]
      let denom = max_f64(max_f64(abs_f64(fd), abs_f64(ag)), 1.0e-8f64)
      let rel = abs_f64(fd - ag) / denom
      if rel > max_rel_err {
        max_rel_err = rel
      }
      print_str("  param[")
      print_i64(i as i64)
      print_str("] analytic=")
      print_f64(ag)
      print_str(" fd=")
      print_f64(fd)
      print_str(" rel_err=")
      print_f64(rel)
      print_str("\n")
    }
    print_str("Central FD check (200-step Pacejka): max_rel_err = ")
    print_f64(max_rel_err)
    print_str("\n")
    if max_rel_err >= 1.0e-6f64 {
      print_str("FAIL: FD check exceeded 1e-6!")
      print_str("\n")
      exit_code = 1
    } else {
      // 2. AdamW Optimization in Pure Phase (80 steps)
      let init_loss = forward_pacejka_200(theta, tr, metrics)
      let init_score = metrics[1]
      let init_smooth = metrics[2]
      let lr = 0.025f64
      let b1 = 0.9f64
      let b2 = 0.999f64
      let t_start = now_ns()
      for step in 1..81 {
        let _l = forward_pacejka_200(theta, tr, metrics)
        backward_pacejka_200(theta, tr, grad)
        let bc1 = 1.0f64 - exp(step as f64 * log(b1))
        let bc2 = 1.0f64 - exp(step as f64 * log(b2))
        for i in 0..6 {
          let g = clamp_f64(grad[i], -5.0f64, 5.0f64)
          m[i] = b1 * m[i] + (1.0f64 - b1) * g
          v[i] = b2 * v[i] + (1.0f64 - b2) * (g * g)
          let mhat = m[i] / bc1
          let vhat = v[i] / bc2
          theta[i] -= lr * mhat / (sqrt(vhat) + 1.0e-8f64)
        }
        theta[0] = clamp_f64(theta[0], 3.0f64, 10.0f64)
        theta[1] = clamp_f64(theta[1], 1.1f64, 1.9f64)
        theta[2] = clamp_f64(theta[2], 0.05f64, 0.35f64)
        theta[3] = clamp_f64(theta[3], 0.1f64, 2.0f64)
        theta[4] = clamp_f64(theta[4], 0.05f64, 1.0f64)
        theta[5] = clamp_f64(theta[5], 0.1f64, 1.2f64)
      }
      let opt_ms = (now_ns() - t_start) as f64 / 1.0e6f64
      let final_loss = forward_pacejka_200(theta, tr, metrics)
      let final_score = metrics[1]
      let final_smooth = metrics[2]
      print_str("AdamW (80 steps, ")
      print_f64(opt_ms)
      print_str(" ms): loss ")
      print_f64(init_loss)
      print_str(" -> ")
      print_f64(final_loss)
      print_str(" | drift_score ")
      print_f64(init_score)
      print_str(" -> ")
      print_f64(final_score)
      print_str(" | steer_var ")
      print_f64(init_smooth)
      print_str(" -> ")
      print_f64(final_smooth)
      print_str("\n")
      // 3. O(1) contiguous region-snapshot Quantum-Branching Timeline MCTS (16 parallel future timelines, 0 heap allocs)
      let mut ring = alloc<f64>(160) in qd
      let mut traj_x = alloc<f64>(640) in qd
      let mut traj_y = alloc<f64>(640) in qd
      let mut traj_yaw = alloc<f64>(640) in qd
      let mut anchor = alloc<f64>(10) in qd
      let s0 = 201usize
      for f in 0..9 {
        anchor[f] = tr[f * s0 + 40]
      }
      anchor[9] = 0.0f64
      let qt_start = now_ns()
      for b in 0..16 {
        let off = b * 10
        for f in 0..10 {
          ring[off + f] = anchor[f]
        }
        let steer_bias = (b as f64 - 7.5f64) * 0.032f64
        let thr_bias = ((b % 4) as f64 - 1.5f64) * 0.08f64
        for s in 0..40 {
          step_quantum_branch(ring, b, theta, 40 + s, steer_bias, thr_bias)
          let idx = b * 40 + s
          traj_x[idx] = ring[off + 0]
          traj_y[idx] = ring[off + 1]
          traj_yaw[idx] = ring[off + 2]
        }
      }
      let qt_us = (now_ns() - qt_start) as f64 / 1.0e3f64
      let mut best_idx = alloc<usize>(4) in qd
      let mut used = alloc<i32>(16) in qd
      for b in 0..16 {
        used[b] = 0
      }
      for k in 0..4 {
        let mut bi = 0usize
        let mut bs = -1.0e9f64
        for b in 0..16 {
          if used[b] == 0 && ring[b * 10 + 9] > bs {
            bs = ring[b * 10 + 9]
            bi = b
          }
        }
        best_idx[k] = bi
        used[bi] = 1
      }
      print_str("O(1) Region-Snapshot Quantum MCTS (16 timelines x 40 steps = 640 states): ")
      print_f64(qt_us)
      print_str(" us (0 per-step heap allocs)")
      print_str("\n")
      for k in 0..4 {
        let bi = best_idx[k]
        let off = bi * 10
        print_str("  Rank ")
        print_i64((k + 1) as i64)
        print_str(": timeline[")
        print_i64(bi as i64)
        print_str("] score=")
        print_f64(ring[off + 9])
        print_str(" end=(")
        print_f64(ring[off + 0])
        print_str(", ")
        print_f64(ring[off + 1])
        print_str(")")
        print_str("\n")
      }
      for k in 0..4 {
        let bi = best_idx[k]
        let mut s = 0usize
        while s < 40 {
          let idx = bi * 40 + s
          let rx = traj_x[idx] - anchor[0]
          let ry = traj_y[idx] - anchor[1]
          print_str("QT ")
          print_i64(k as i64)
          print_str(" ")
          print_i64(s as i64)
          print_str(" ")
          print_f64(rx)
          print_str(" ")
          print_f64(ry)
          print_str(" ")
          print_f64(traj_yaw[idx])
          print_str("\n")
          s += 4
        }
      }
    }
  }
  exit_code
}
