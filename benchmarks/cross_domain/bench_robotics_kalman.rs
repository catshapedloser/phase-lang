fn run_kalman_pid(steps: usize) -> i64 {
    let mut x_est = 0.0f64;
    let mut p_err = 1.0f64;
    let q = 0.001f64;
    let r = 0.05f64;
    let mut integral = 0.0f64;
    let mut prev_err = 0.0f64;
    let dt = 0.001f64;
    let kp = 2.4f64;
    let ki = 0.35f64;
    let kd = 0.08f64;
    let mut target = 10.0f64;
    let mut acc = 0.0f64;
    for i in 0..steps {
        if (i % 10000) == 0 {
            target = if target > 5.0 { 2.0 } else { 10.0 };
        }
        let noise = ((i.wrapping_mul(1103515245).wrapping_add(12345) % 1024) as f64) * 0.0002 - 0.1;
        let z = x_est + (target - x_est) * 0.02 + noise;
        let p_pred = p_err + q;
        let k_gain = p_pred / (p_pred + r);
        x_est = x_est + k_gain * (z - x_est);
        p_err = (1.0 - k_gain) * p_pred;
        let err = target - x_est;
        integral = integral + err * dt;
        let deriv = (err - prev_err) / dt;
        let u = kp * err + ki * integral + kd * deriv;
        prev_err = err;
        x_est = x_est + u * dt * 0.1;
        acc = acc + u * 0.000001;
    }
    (acc * 1000.0) as i64
}

fn main() {
    println!("{}", run_kalman_pid(10000000));
}
