// Real-Time Robotics EKF-SLAM Pose & Landmark Filter Benchmark
// 2,048 parallel EKF-SLAM hypotheses x 64 measurement update steps x 4 landmarks
// Zero-GC region arena + structured `par for` + 0 bounds-check traps in hot worker loop.

fn main() -> i32 {
    let n: usize = 2048;
    let steps: usize = 64;
    let dt: f64 = 0.05;
    let q_pos: f64 = 0.0025;
    let q_th: f64 = 0.001;
    let r_noise: f64 = 0.04;
    let b_noise: f64 = 0.02;
    let lm_gain: f64 = 0.06;

    region r {
        let mut out_x: &mut [f64] = alloc<f64>(n) in r;
        let mut out_y: &mut [f64] = alloc<f64>(n) in r;
        let mut out_th: &mut [f64] = alloc<f64>(n) in r;
        let mut out_score: &mut [f64] = alloc<f64>(n) in r;

        par for k in 0..n {
            let kf: f64 = (k as f64) * 0.00048828125; // k / 2048.0
            let mut x: f64 = (kf - 0.5) * 0.8;
            let mut y: f64 = (((k * 29) & 63) as f64) * 0.0125 - 0.4;
            let mut th: f64 = (kf - 0.5) * 0.5;

            let mut p00: f64 = 0.15;
            let mut p01: f64 = 0.01;
            let mut p02: f64 = 0.005;
            let mut p11: f64 = 0.15;
            let mut p12: f64 = -0.005;
            let mut p22: f64 = 0.08;

            let mut lx0: f64 = 2.4 + kf * 0.2;
            let mut ly0: f64 = 1.6 - kf * 0.1;
            let mut lx1: f64 = 5.2 - kf * 0.15;
            let mut ly1: f64 = -1.4 + kf * 0.2;
            let mut lx2: f64 = 4.1 + kf * 0.1;
            let mut ly2: f64 = 3.8 - kf * 0.15;
            let mut lx3: f64 = 7.6 - kf * 0.2;
            let mut ly3: f64 = 2.1 + kf * 0.1;

            for s in 0..steps {
                let sf: f64 = (s as f64) * 0.015625;
                let v: f64 = 1.1 + 0.35 * kf - 0.2 * sf;
                let w: f64 = (kf - 0.5) * 0.65 + ((((k * 17 + s * 31) & 31) as f64) - 15.5) * 0.012;

                // Motion prediction with Taylor sin/cos (exact parity across languages)
                let th2: f64 = th * th;
                let sth: f64 = th * (1.0 - th2 * (0.16666666666666666 - th2 * 0.008333333333333333));
                let cth: f64 = 1.0 - th2 * (0.5 - th2 * 0.041666666666666664);

                x = x + v * cth * dt;
                y = y + v * sth * dt;
                th = th + w * dt;
                if th > 1.4 {
                    th = 1.4;
                } else if th < -1.4 {
                    th = -1.4;
                }

                // Covariance prediction: P = F * P * F^T + Q
                let f02: f64 = -v * sth * dt;
                let f12: f64 = v * cth * dt;
                let np00: f64 = p00 + 2.0 * f02 * p02 + f02 * f02 * p22 + q_pos;
                let np01: f64 = p01 + f12 * p02 + f02 * p12 + f02 * f12 * p22;
                let np02: f64 = p02 + f02 * p22;
                let np11: f64 = p11 + 2.0 * f12 * p12 + f12 * f12 * p22 + q_pos;
                let np12: f64 = p12 + f12 * p22;
                let np22: f64 = p22 + q_th;
                p00 = np00;
                p01 = np01;
                p02 = np02;
                p11 = np11;
                p12 = np12;
                p22 = np22;

                let pth2: f64 = th * th;
                let psth: f64 = th * (1.0 - pth2 * (0.16666666666666666 - pth2 * 0.008333333333333333));
                let pcth: f64 = 1.0 - pth2 * (0.5 - pth2 * 0.041666666666666664);

                // 4-landmark range + bearing EKF-SLAM update
                for j in 0..4 {
                    let mut lx: f64 = lx0;
                    let mut ly: f64 = ly0;
                    if j == 1 {
                        lx = lx1;
                        ly = ly1;
                    } else if j == 2 {
                        lx = lx2;
                        ly = ly2;
                    } else if j == 3 {
                        lx = lx3;
                        ly = ly3;
                    }

                    let dx: f64 = lx - x;
                    let dy: f64 = ly - y;
                    let q: f64 = dx * dx + dy * dy + 0.01;
                    let r_pred: f64 = sqrt(q);
                    let inv_r: f64 = 1.0 / r_pred;
                    let inv_q: f64 = 1.0 / q;
                    let b_pred: f64 = (dy * pcth - dx * psth) * inv_r;

                    let noise_r: f64 = ((((k * 13 + s * 7 + j * 19) & 31) as f64) - 15.5) * 0.004;
                    let noise_b: f64 = ((((k * 23 + s * 11 + j * 29) & 31) as f64) - 15.5) * 0.002;
                    let nu_r: f64 = noise_r + 0.015 * (1.0 - sf) - 0.002 * r_pred;
                    let nu_b: f64 = noise_b - 0.008 * (kf - 0.5) - 0.01 * b_pred;

                    // Range Kalman update
                    let hr0: f64 = -dx * inv_r;
                    let hr1: f64 = -dy * inv_r;
                    let hp0: f64 = hr0 * p00 + hr1 * p01;
                    let hp1: f64 = hr0 * p01 + hr1 * p11;
                    let hp2: f64 = hr0 * p02 + hr1 * p12;
                    let inv_sr: f64 = 1.0 / (hr0 * hp0 + hr1 * hp1 + r_noise);
                    let kr0: f64 = hp0 * inv_sr;
                    let kr1: f64 = hp1 * inv_sr;
                    let kr2: f64 = hp2 * inv_sr;

                    x = x + kr0 * nu_r;
                    y = y + kr1 * nu_r;
                    th = th + kr2 * nu_r;
                    p00 = p00 - kr0 * hp0;
                    p01 = p01 - kr0 * hp1;
                    p02 = p02 - kr0 * hp2;
                    p11 = p11 - kr1 * hp1;
                    p12 = p12 - kr1 * hp2;
                    p22 = p22 - kr2 * hp2;

                    // Bearing Kalman update
                    let hb0: f64 = dy * inv_q;
                    let hb1: f64 = -dx * inv_q;
                    let bp0: f64 = hb0 * p00 + hb1 * p01 - p02;
                    let bp1: f64 = hb0 * p01 + hb1 * p11 - p12;
                    let bp2: f64 = hb0 * p02 + hb1 * p12 - p22;
                    let inv_sb: f64 = 1.0 / (hb0 * bp0 + hb1 * bp1 - bp2 + b_noise);
                    let kb0: f64 = bp0 * inv_sb;
                    let kb1: f64 = bp1 * inv_sb;
                    let kb2: f64 = bp2 * inv_sb;

                    x = x + kb0 * nu_b;
                    y = y + kb1 * nu_b;
                    th = th + kb2 * nu_b;
                    p00 = p00 - kb0 * bp0;
                    p01 = p01 - kb0 * bp1;
                    p02 = p02 - kb0 * bp2;
                    p11 = p11 - kb1 * bp1;
                    p12 = p12 - kb1 * bp2;
                    p22 = p22 - kb2 * bp2;

                    if th > 1.4 {
                        th = 1.4;
                    } else if th < -1.4 {
                        th = -1.4;
                    }
                    if p00 < 0.0001 { p00 = 0.0001; }
                    if p11 < 0.0001 { p11 = 0.0001; }
                    if p22 < 0.0001 { p22 = 0.0001; }

                    // Coupled landmark map estimate refinement
                    lx = lx + lm_gain * (nu_r * dx * inv_r - nu_b * dy * inv_r);
                    ly = ly + lm_gain * (nu_r * dy * inv_r + nu_b * dx * inv_r);
                    if j == 0 {
                        lx0 = lx;
                        ly0 = ly;
                    } else if j == 1 {
                        lx1 = lx;
                        ly1 = ly;
                    } else if j == 2 {
                        lx2 = lx;
                        ly2 = ly;
                    } else {
                        lx3 = lx;
                        ly3 = ly;
                    }
                }
            }

            out_x[k] = x;
            out_y[k] = y;
            out_th[k] = th;
            out_score[k] = p00 + p11 + p22 + (lx0 + ly0 + lx1 + ly1 + lx2 + ly2 + lx3 + ly3) * 0.05;
        }

        let mut chk: i64 = 0;
        for k in 0..n {
            chk = chk + (((out_x[k] + out_y[k] + out_th[k] + out_score[k]) * 100.0) as i64);
        }
        print_i64(chk);
    }
    return 0;
}
