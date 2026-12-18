fn main() {
    let n: usize = 2048;
    let steps: usize = 64;
    let dt: f64 = 0.05;
    let q_pos: f64 = 0.0025;
    let q_th: f64 = 0.001;
    let r_noise: f64 = 0.04;
    let b_noise: f64 = 0.02;
    let lm_gain: f64 = 0.06;

    let mut out_x = vec![0.0f64; n];
    let mut out_y = vec![0.0f64; n];
    let mut out_th = vec![0.0f64; n];
    let mut out_score = vec![0.0f64; n];

    for k in 0..n {
        let kf = (k as f64) * 0.00048828125;
        let mut x = (kf - 0.5) * 0.8;
        let mut y = (((k * 29) & 63) as f64) * 0.0125 - 0.4;
        let mut th = (kf - 0.5) * 0.5;

        let mut p00 = 0.15;
        let mut p01 = 0.01;
        let mut p02 = 0.005;
        let mut p11 = 0.15;
        let mut p12 = -0.005;
        let mut p22 = 0.08;

        let mut lx0 = 2.4 + kf * 0.2;
        let mut ly0 = 1.6 - kf * 0.1;
        let mut lx1 = 5.2 - kf * 0.15;
        let mut ly1 = -1.4 + kf * 0.2;
        let mut lx2 = 4.1 + kf * 0.1;
        let mut ly2 = 3.8 - kf * 0.15;
        let mut lx3 = 7.6 - kf * 0.2;
        let mut ly3 = 2.1 + kf * 0.1;

        for s in 0..steps {
            let sf = (s as f64) * 0.015625;
            let v = 1.1 + 0.35 * kf - 0.2 * sf;
            let w = (kf - 0.5) * 0.65 + ((((k * 17 + s * 31) & 31) as f64) - 15.5) * 0.012;

            let th2 = th * th;
            let sth = th * (1.0 - th2 * (0.16666666666666666 - th2 * 0.008333333333333333));
            let cth = 1.0 - th2 * (0.5 - th2 * 0.041666666666666664);

            x += v * cth * dt;
            y += v * sth * dt;
            th += w * dt;
            if th > 1.4 {
                th = 1.4;
            } else if th < -1.4 {
                th = -1.4;
            }

            let f02 = -v * sth * dt;
            let f12 = v * cth * dt;
            let np00 = p00 + 2.0 * f02 * p02 + f02 * f02 * p22 + q_pos;
            let np01 = p01 + f12 * p02 + f02 * p12 + f02 * f12 * p22;
            let np02 = p02 + f02 * p22;
            let np11 = p11 + 2.0 * f12 * p12 + f12 * f12 * p22 + q_pos;
            let np12 = p12 + f12 * p22;
            let np22 = p22 + q_th;
            p00 = np00;
            p01 = np01;
            p02 = np02;
            p11 = np11;
            p12 = np12;
            p22 = np22;

            let pth2 = th * th;
            let psth = th * (1.0 - pth2 * (0.16666666666666666 - pth2 * 0.008333333333333333));
            let pcth = 1.0 - pth2 * (0.5 - pth2 * 0.041666666666666664);

            for j in 0..4usize {
                let (mut lx, mut ly) = match j {
                    0 => (lx0, ly0),
                    1 => (lx1, ly1),
                    2 => (lx2, ly2),
                    _ => (lx3, ly3),
                };

                let dx = lx - x;
                let dy = ly - y;
                let q = dx * dx + dy * dy + 0.01;
                let r_pred = q.sqrt();
                let inv_r = 1.0 / r_pred;
                let inv_q = 1.0 / q;
                let b_pred = (dy * pcth - dx * psth) * inv_r;

                let noise_r = ((((k * 13 + s * 7 + j * 19) & 31) as f64) - 15.5) * 0.004;
                let noise_b = ((((k * 23 + s * 11 + j * 29) & 31) as f64) - 15.5) * 0.002;
                let nu_r = noise_r + 0.015 * (1.0 - sf) - 0.002 * r_pred;
                let nu_b = noise_b - 0.008 * (kf - 0.5) - 0.01 * b_pred;

                let hr0 = -dx * inv_r;
                let hr1 = -dy * inv_r;
                let hp0 = hr0 * p00 + hr1 * p01;
                let hp1 = hr0 * p01 + hr1 * p11;
                let hp2 = hr0 * p02 + hr1 * p12;
                let inv_sr = 1.0 / (hr0 * hp0 + hr1 * hp1 + r_noise);
                let kr0 = hp0 * inv_sr;
                let kr1 = hp1 * inv_sr;
                let kr2 = hp2 * inv_sr;

                x += kr0 * nu_r;
                y += kr1 * nu_r;
                th += kr2 * nu_r;
                p00 -= kr0 * hp0;
                p01 -= kr0 * hp1;
                p02 -= kr0 * hp2;
                p11 -= kr1 * hp1;
                p12 -= kr1 * hp2;
                p22 -= kr2 * hp2;

                let hb0 = dy * inv_q;
                let hb1 = -dx * inv_q;
                let bp0 = hb0 * p00 + hb1 * p01 - p02;
                let bp1 = hb0 * p01 + hb1 * p11 - p12;
                let bp2 = hb0 * p02 + hb1 * p12 - p22;
                let inv_sb = 1.0 / (hb0 * bp0 + hb1 * bp1 - bp2 + b_noise);
                let kb0 = bp0 * inv_sb;
                let kb1 = bp1 * inv_sb;
                let kb2 = bp2 * inv_sb;

                x += kb0 * nu_b;
                y += kb1 * nu_b;
                th += kb2 * nu_b;
                p00 -= kb0 * bp0;
                p01 -= kb0 * bp1;
                p02 -= kb0 * bp2;
                p11 -= kb1 * bp1;
                p12 -= kb1 * bp2;
                p22 -= kb2 * bp2;

                if th > 1.4 {
                    th = 1.4;
                } else if th < -1.4 {
                    th = -1.4;
                }
                if p00 < 0.0001 { p00 = 0.0001; }
                if p11 < 0.0001 { p11 = 0.0001; }
                if p22 < 0.0001 { p22 = 0.0001; }

                lx += lm_gain * (nu_r * dx * inv_r - nu_b * dy * inv_r);
                ly += lm_gain * (nu_r * dy * inv_r + nu_b * dx * inv_r);
                match j {
                    0 => { lx0 = lx; ly0 = ly; }
                    1 => { lx1 = lx; ly1 = ly; }
                    2 => { lx2 = lx; ly2 = ly; }
                    _ => { lx3 = lx; ly3 = ly; }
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
        chk += ((out_x[k] + out_y[k] + out_th[k] + out_score[k]) * 100.0) as i64;
    }
    println!("{}", chk);
}
