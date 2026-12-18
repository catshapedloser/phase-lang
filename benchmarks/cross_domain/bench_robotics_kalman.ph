pub fn run_kalman_pid(steps: usize) -> i64 {
  let mut x_est = 0.0
  let mut p_err = 1.0
  let q = 0.001
  let r = 0.05
  let mut integral = 0.0
  let mut prev_err = 0.0
  let dt = 0.001
  let kp = 2.4
  let ki = 0.35
  let kd = 0.08
  let mut target = 10.0
  let mut acc = 0.0
  for i in 0..steps {
    if (i % 10000) == 0 {
      target = if target > 5.0 { 2.0 } else { 10.0 }
    }
    let noise = (((i * 1103515245 + 12345) % 1024) as f64) * 0.0002 - 0.1
    let z = x_est + (target - x_est) * 0.02 + noise
    let p_pred = p_err + q
    let k_gain = p_pred / (p_pred + r)
    x_est = x_est + k_gain * (z - x_est)
    p_err = (1.0 - k_gain) * p_pred
    let err = target - x_est
    integral = integral + err * dt
    let deriv = (err - prev_err) / dt
    let u = kp * err + ki * integral + kd * deriv
    prev_err = err
    x_est = x_est + u * dt * 0.1
    acc = acc + u * 0.000001
  }
  (acc * 1000.0) as i64
}

pub fn main() {
  let res = run_kalman_pid(10000000)
  print_i64(res)
}
