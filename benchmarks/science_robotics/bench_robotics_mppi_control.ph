// Real-Time Robotics Model Predictive Path Integral (MPPI) Trajectory Controller
// 4,096 rollouts x 64 horizon steps x 20 control ticks (5.24M nonlinear robot steps)
// Zero-GC region arena + structured par for + LLVM sqrt intrinsic vectorization.

fn main() -> i32 {
    let rollouts: usize = 4096;
    let horizon: usize = 64;
    let ticks: usize = 20;
    let dt: f64 = 0.05;
    let goal_x: f64 = 8.0;
    let goal_y: f64 = 6.0;
    let obs_x: f64 = 4.0;
    let obs_y: f64 = 3.2;
    let obs_r: f64 = 1.4;

    region r {
        let mut costs: &mut [f64] = alloc<f64>(rollouts) in r;
        let mut u_steer: &mut [f64] = alloc<f64>(rollouts) in r;
        let mut u_accel: &mut [f64] = alloc<f64>(rollouts) in r;

        let mut total_chk: i64 = 0;
        let mut rob_x: f64 = 0.0;
        let mut rob_y: f64 = 0.0;
        let mut rob_v: f64 = 1.0;
        let mut rob_th: f64 = 0.35;

        for t in 0..ticks {
            let rx0: f64 = rob_x;
            let ry0: f64 = rob_y;
            let rv0: f64 = rob_v;
            let rth0: f64 = rob_th;
            let t_off: f64 = (t as f64) * 0.017;

            par for k in 0..rollouts {
                let kf: f64 = (k as f64) * 0.000244140625;
                let steer_base: f64 = (kf - 0.5) * 1.4 + t_off * 0.1;
                let accel_base: f64 = (((k * 37 + t * 13) & 63) as f64) * 0.03125 - 1.0;

                let mut x: f64 = rx0;
                let mut y: f64 = ry0;
                let mut v: f64 = rv0;
                let mut th: f64 = rth0;
                let mut cost: f64 = 0.0;

                for h in 0..horizon {
                    let hf: f64 = (h as f64) * 0.015625;
                    let w: f64 = steer_base * (1.0 - 0.3 * hf);
                    let a: f64 = accel_base * (1.0 - 0.2 * hf);

                    let th2: f64 = th * th;
                    let sth: f64 = th * (1.0 - th2 * (0.16666666666666666 - th2 * 0.008333333333333333));
                    let cth: f64 = 1.0 - th2 * (0.5 - th2 * 0.041666666666666664);

                    x = x + v * cth * dt;
                    y = y + v * sth * dt;
                    v = v + a * dt;
                    if v < 0.2 {
                        v = 0.2;
                    } else if v > 4.5 {
                        v = 4.5;
                    }
                    th = th + w * dt;
                    if th > 1.5 {
                        th = 1.5;
                    } else if th < -1.5 {
                        th = -1.5;
                    }

                    let gx: f64 = goal_x - x;
                    let gy: f64 = goal_y - y;
                    let gdist: f64 = sqrt(gx * gx + gy * gy + 0.0001);

                    let ox: f64 = x - obs_x;
                    let oy: f64 = y - obs_y;
                    let odist: f64 = sqrt(ox * ox + oy * oy + 0.0001);
                    let pen: f64 = if odist < obs_r { (obs_r - odist) * 25.0 } else { 0.0 };

                    cost = cost + gdist * 0.4 + pen + w * w * 0.15 + a * a * 0.08;
                }
                costs[k] = cost;
                u_steer[k] = steer_base;
                u_accel[k] = accel_base;
            }

            let mut best_k: usize = 0;
            let mut best_c: f64 = costs[0];
            for k in 1..rollouts {
                if costs[k] < best_c {
                    best_c = costs[k];
                    best_k = k;
                }
            }
            let bw: f64 = u_steer[best_k];
            let ba: f64 = u_accel[best_k];
            let th2: f64 = rob_th * rob_th;
            let sth: f64 = rob_th * (1.0 - th2 * (0.16666666666666666 - th2 * 0.008333333333333333));
            let cth: f64 = 1.0 - th2 * (0.5 - th2 * 0.041666666666666664);
            rob_x = rob_x + rob_v * cth * dt;
            rob_y = rob_y + rob_v * sth * dt;
            rob_v = rob_v + ba * dt;
            if rob_v < 0.2 { rob_v = 0.2; } else if rob_v > 4.5 { rob_v = 4.5; }
            rob_th = rob_th + bw * dt;
            if rob_th > 1.5 { rob_th = 1.5; } else if rob_th < -1.5 { rob_th = -1.5; }

            total_chk = total_chk + ((best_c * 100.0) as i64) + (best_k as i64);
        }
        print_i64(total_chk);
    }
    return 0;
}
