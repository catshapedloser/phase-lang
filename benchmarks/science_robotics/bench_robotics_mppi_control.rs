fn main() {
    let rollouts: usize = 4096;
    let horizon: usize = 64;
    let ticks: usize = 20;
    let dt: f64 = 0.05;
    let goal_x: f64 = 8.0;
    let goal_y: f64 = 6.0;
    let obs_x: f64 = 4.0;
    let obs_y: f64 = 3.2;
    let obs_r: f64 = 1.4;

    let mut costs = vec![0.0f64; rollouts];
    let mut u_steer = vec![0.0f64; rollouts];
    let mut u_accel = vec![0.0f64; rollouts];

    let mut total_chk: i64 = 0;
    let mut rob_x: f64 = 0.0;
    let mut rob_y: f64 = 0.0;
    let mut rob_v: f64 = 1.0;
    let mut rob_th: f64 = 0.35;

    for t in 0..ticks {
        let rx0 = rob_x; let ry0 = rob_y; let rv0 = rob_v; let rth0 = rob_th;
        let t_off = (t as f64) * 0.017;

        for k in 0..rollouts {
            let kf = (k as f64) * 0.000244140625;
            let steer_base = (kf - 0.5) * 1.4 + t_off * 0.1;
            let accel_base = (((k * 37 + t * 13) & 63) as f64) * 0.03125 - 1.0;

            let mut x = rx0; let mut y = ry0; let mut v = rv0; let mut th = rth0;
            let mut cost = 0.0f64;
            for h in 0..horizon {
                let hf = (h as f64) * 0.015625;
                let w = steer_base * (1.0 - 0.3 * hf);
                let a = accel_base * (1.0 - 0.2 * hf);

                let th2 = th * th;
                let sth = th * (1.0 - th2 * (0.16666666666666666 - th2 * 0.008333333333333333));
                let cth = 1.0 - th2 * (0.5 - th2 * 0.041666666666666664);

                x += v * cth * dt;
                y += v * sth * dt;
                v += a * dt;
                if v < 0.2 { v = 0.2; } else if v > 4.5 { v = 4.5; }
                th += w * dt;
                if th > 1.5 { th = 1.5; } else if th < -1.5 { th = -1.5; }

                let gx = goal_x - x; let gy = goal_y - y;
                let gdist = (gx * gx + gy * gy + 0.0001).sqrt();
                let ox = x - obs_x; let oy = y - obs_y;
                let odist = (ox * ox + oy * oy + 0.0001).sqrt();
                let pen = if odist < obs_r { (obs_r - odist) * 25.0 } else { 0.0 };

                cost += gdist * 0.4 + pen + w * w * 0.15 + a * a * 0.08;
            }
            costs[k] = cost;
            u_steer[k] = steer_base;
            u_accel[k] = accel_base;
        }

        let mut best_k = 0usize;
        let mut best_c = costs[0];
        for k in 1..rollouts {
            if costs[k] < best_c {
                best_c = costs[k];
                best_k = k;
            }
        }
        let bw = u_steer[best_k]; let ba = u_accel[best_k];
        let th2 = rob_th * rob_th;
        let sth = rob_th * (1.0 - th2 * (0.16666666666666666 - th2 * 0.008333333333333333));
        let cth = 1.0 - th2 * (0.5 - th2 * 0.041666666666666664);
        rob_x += rob_v * cth * dt;
        rob_y += rob_v * sth * dt;
        rob_v += ba * dt;
        if rob_v < 0.2 { rob_v = 0.2; } else if rob_v > 4.5 { rob_v = 4.5; }
        rob_th += bw * dt;
        if rob_th > 1.5 { rob_th = 1.5; } else if rob_th < -1.5 { rob_th = -1.5; }

        total_chk += (best_c * 100.0) as i64 + (best_k as i64);
    }
    println!("{}", total_chk);
}
