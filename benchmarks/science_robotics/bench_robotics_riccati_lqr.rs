// Real-Time Robotics & Scientific Control Benchmark: Batched Discrete-Time LQR / Riccati Optimal Control (Rust)
// 4,096 parallel 6-state, 2-control autonomous planar craft agents x 64 horizon steps (4 receding-horizon passes)

fn main() {
    let n: usize = 4096;
    let horizon: usize = 64;
    let passes: usize = 4;
    let dt: f64 = 0.05;

    let q0: f64 = 4.0;
    let q1: f64 = 4.0;
    let q2: f64 = 2.5;
    let q3: f64 = 0.6;
    let q4: f64 = 0.6;
    let q5: f64 = 0.35;
    let r0: f64 = 0.45;
    let r1: f64 = 0.30;

    let mut out_cost = vec![0.0f64; n];
    let mut out_trace = vec![0.0f64; n];
    let mut out_px = vec![0.0f64; n];
    let mut out_py = vec![0.0f64; n];

    for k in 0..n {
        let kf = (k as f64) * 0.000244140625;
        let km1 = (((k * 17) & 63) as f64) * 0.015625;
        let km2 = (((k * 31 + 7) & 63) as f64) * 0.015625;

        let dv = 0.96 - 0.04 * kf;
        let dw = 0.92 - 0.05 * km1;
        let gx = 0.35 + 0.10 * kf;
        let gy = 0.08 * (km2 - 0.5);
        let kth = -0.06 - 0.03 * kf;

        let b30 = 0.04 + 0.015 * km1;
        let b31 = 0.012 * (kf - 0.5);
        let b40 = 0.18 + 0.04 * kf;
        let b41 = 0.015 * (km2 - 0.5);
        let b50 = 0.01 * (km1 - 0.5);
        let b51 = 0.22 + 0.05 * km2;

        let mut x0 = (kf - 0.5) * 2.4;
        let mut x1 = (km1 - 0.5) * 2.0;
        let mut x2 = (km2 - 0.5) * 0.4;
        let mut x3 = (km2 - 0.5) * 0.8;
        let mut x4 = (kf - 0.5) * 0.6;
        let mut x5 = (km1 - 0.5) * 0.3;

        let mut total_cost = 0.0;
        let mut final_trace = 0.0;

        for pass in 0..passes {
            let pf = (pass as f64) * 0.25;
            let a32 = gx + 0.02 * pf;
            let a42 = gy - 0.01 * pf;
            let a52 = kth - 0.005 * pf;

            let mut p00 = q0 * 1.5;
            let mut p01 = 0.0;
            let mut p02 = 0.0;
            let mut p03 = 0.0;
            let mut p04 = 0.0;
            let mut p05 = 0.0;
            let mut p11 = q1 * 1.5;
            let mut p12 = 0.0;
            let mut p13 = 0.0;
            let mut p14 = 0.0;
            let mut p15 = 0.0;
            let mut p22 = q2 * 1.5;
            let mut p23 = 0.0;
            let mut p24 = 0.0;
            let mut p25 = 0.0;
            let mut p33 = q3 * 1.5;
            let mut p34 = 0.0;
            let mut p35 = 0.0;
            let mut p44 = q4 * 1.5;
            let mut p45 = 0.0;
            let mut p55 = q5 * 1.5;

            let mut k00 = 0.0;
            let mut k01 = 0.0;
            let mut k02 = 0.0;
            let mut k03 = 0.0;
            let mut k04 = 0.0;
            let mut k05 = 0.0;
            let mut k10 = 0.0;
            let mut k11 = 0.0;
            let mut k12 = 0.0;
            let mut k13 = 0.0;
            let mut k14 = 0.0;
            let mut k15 = 0.0;

            for _h in 0..horizon {
                let m02 = p02 + a32 * p03 + a42 * p04 + a52 * p05;
                let m12 = p12 + a32 * p13 + a42 * p14 + a52 * p15;
                let m22 = p22 + a32 * p23 + a42 * p24 + a52 * p25;
                let m32 = p23 + a32 * p33 + a42 * p34 + a52 * p35;
                let m42 = p24 + a32 * p34 + a42 * p44 + a52 * p45;
                let m52 = p25 + a32 * p35 + a42 * p45 + a52 * p55;

                let m03 = dt * p00 + dv * p03;
                let m13 = dt * p01 + dv * p13;
                let m23 = dt * p02 + dv * p23;
                let m33 = dt * p03 + dv * p33;
                let m43 = dt * p04 + dv * p34;
                let m53 = dt * p05 + dv * p35;

                let m04 = dt * p01 + dv * p04;
                let m14 = dt * p11 + dv * p14;
                let m24 = dt * p12 + dv * p24;
                let m34 = dt * p13 + dv * p34;
                let m44 = dt * p14 + dv * p44;
                let m54 = dt * p15 + dv * p45;

                let m05 = dt * p02 + dw * p05;
                let m15 = dt * p12 + dw * p15;
                let m25 = dt * p22 + dw * p25;
                let m35 = dt * p23 + dw * p35;
                let m45 = dt * p24 + dw * p45;
                let m55 = dt * p25 + dw * p55;

                let apa00 = p00;
                let apa01 = p01;
                let apa02 = m02;
                let apa03 = m03;
                let apa04 = m04;
                let apa05 = m05;
                let apa11 = p11;
                let apa12 = m12;
                let apa13 = m13;
                let apa14 = m14;
                let apa15 = m15;
                let apa22 = m22 + a32 * m32 + a42 * m42 + a52 * m52;
                let apa23 = m23 + a32 * m33 + a42 * m43 + a52 * m53;
                let apa24 = m24 + a32 * m34 + a42 * m44 + a52 * m54;
                let apa25 = m25 + a32 * m35 + a42 * m45 + a52 * m55;
                let apa33 = dt * m03 + dv * m33;
                let apa34 = dt * m04 + dv * m34;
                let apa35 = dt * m05 + dv * m35;
                let apa44 = dt * m14 + dv * m44;
                let apa45 = dt * m15 + dv * m45;
                let apa55 = dt * m25 + dw * m55;

                let g00 = b30 * p03 + b40 * p04 + b50 * p05;
                let g01 = b30 * p13 + b40 * p14 + b50 * p15;
                let g02 = b30 * m32 + b40 * m42 + b50 * m52;
                let g03 = b30 * m33 + b40 * m43 + b50 * m53;
                let g04 = b30 * m34 + b40 * m44 + b50 * m54;
                let g05 = b30 * m35 + b40 * m45 + b50 * m55;

                let g10 = b31 * p03 + b41 * p04 + b51 * p05;
                let g11 = b31 * p13 + b41 * p14 + b51 * p15;
                let g12 = b31 * m32 + b41 * m42 + b51 * m52;
                let g13 = b31 * m33 + b41 * m43 + b51 * m53;
                let g14 = b31 * m34 + b41 * m44 + b51 * m54;
                let g15 = b31 * m35 + b41 * m45 + b51 * m55;

                let pb30 = p33 * b30 + p34 * b40 + p35 * b50;
                let pb40 = p34 * b30 + p44 * b40 + p45 * b50;
                let pb50 = p35 * b30 + p45 * b40 + p55 * b50;

                let pb31 = p33 * b31 + p34 * b41 + p35 * b51;
                let pb41 = p34 * b31 + p44 * b41 + p45 * b51;
                let pb51 = p35 * b31 + p45 * b41 + p55 * b51;

                let s00 = r0 + b30 * pb30 + b40 * pb40 + b50 * pb50;
                let s01 = b30 * pb31 + b40 * pb41 + b50 * pb51;
                let s11 = r1 + b31 * pb31 + b41 * pb41 + b51 * pb51;

                let inv_det = 1.0 / (s00 * s11 - s01 * s01);
                let si00 = s11 * inv_det;
                let si01 = -s01 * inv_det;
                let si11 = s00 * inv_det;

                k00 = si00 * g00 + si01 * g10;
                k01 = si00 * g01 + si01 * g11;
                k02 = si00 * g02 + si01 * g12;
                k03 = si00 * g03 + si01 * g13;
                k04 = si00 * g04 + si01 * g14;
                k05 = si00 * g05 + si01 * g15;

                k10 = si01 * g00 + si11 * g10;
                k11 = si01 * g01 + si11 * g11;
                k12 = si01 * g02 + si11 * g12;
                k13 = si01 * g03 + si11 * g13;
                k14 = si01 * g04 + si11 * g14;
                k15 = si01 * g05 + si11 * g15;

                p00 = q0 + apa00 - (g00 * k00 + g10 * k10);
                p01 = apa01 - (g00 * k01 + g10 * k11);
                p02 = apa02 - (g00 * k02 + g10 * k12);
                p03 = apa03 - (g00 * k03 + g10 * k13);
                p04 = apa04 - (g00 * k04 + g10 * k14);
                p05 = apa05 - (g00 * k05 + g10 * k15);

                p11 = q1 + apa11 - (g01 * k01 + g11 * k11);
                p12 = apa12 - (g01 * k02 + g11 * k12);
                p13 = apa13 - (g01 * k03 + g11 * k13);
                p14 = apa14 - (g01 * k04 + g11 * k14);
                p15 = apa15 - (g01 * k05 + g11 * k15);

                p22 = q2 + apa22 - (g02 * k02 + g12 * k12);
                p23 = apa23 - (g02 * k03 + g12 * k13);
                p24 = apa24 - (g02 * k04 + g12 * k14);
                p25 = apa25 - (g02 * k05 + g12 * k15);

                p33 = q3 + apa33 - (g03 * k03 + g13 * k13);
                p34 = apa34 - (g03 * k04 + g13 * k14);
                p35 = apa35 - (g03 * k05 + g13 * k15);

                p44 = q4 + apa44 - (g04 * k04 + g14 * k14);
                p45 = apa45 - (g04 * k05 + g14 * k15);

                p55 = q5 + apa55 - (g05 * k05 + g15 * k15);
            }

            for s in 0..horizon {
                let sf = (s as f64) * 0.015625;
                let ref_x = 0.5 * (1.0 - sf) + 0.15 * pf;
                let ref_y = -0.3 * sf + 0.1 * (kf - 0.5);

                let e0 = x0 - ref_x;
                let e1 = x1 - ref_y;
                let e2 = x2;
                let e3 = x3;
                let e4 = x4;
                let e5 = x5;

                let mut u0 = -(k00 * e0 + k01 * e1 + k02 * e2 + k03 * e3 + k04 * e4 + k05 * e5);
                let mut u1 = -(k10 * e0 + k11 * e1 + k12 * e2 + k13 * e3 + k14 * e4 + k15 * e5);
                if u0 > 4.0 {
                    u0 = 4.0;
                } else if u0 < -4.0 {
                    u0 = -4.0;
                }
                if u1 > 3.0 {
                    u1 = 3.0;
                } else if u1 < -3.0 {
                    u1 = -3.0;
                }

                let stage_cost = q0 * e0 * e0 + q1 * e1 * e1 + q2 * e2 * e2 + q3 * e3 * e3 + q4 * e4 * e4 + q5 * e5 * e5 + r0 * u0 * u0 + r1 * u1 * u1;
                total_cost = total_cost + stage_cost * dt;

                let dist_vx = ((((k * 13 + s * 29 + pass * 11) & 31) as f64) - 15.5) * 0.0008;
                let dist_om = ((((k * 19 + s * 17 + pass * 23) & 31) as f64) - 15.5) * 0.0006;

                let nx0 = x0 + dt * x3;
                let nx1 = x1 + dt * x4;
                let nx2 = x2 + dt * x5;
                let nx3 = a32 * x2 + dv * x3 + b30 * u0 + b31 * u1 + dist_vx;
                let nx4 = a42 * x2 + dv * x4 + b40 * u0 + b41 * u1;
                let nx5 = a52 * x2 + dw * x5 + b50 * u0 + b51 * u1 + dist_om;

                x0 = nx0;
                x1 = nx1;
                x2 = nx2;
                x3 = nx3;
                x4 = nx4;
                x5 = nx5;
            }

            final_trace = p00 + p11 + p22 + p33 + p44 + p55;
        }

        out_cost[k] = total_cost;
        out_trace[k] = final_trace;
        out_px[k] = x0;
        out_py[k] = x1;
    }

    let mut chk: i64 = 0;
    for k in 0..n {
        chk += ((out_cost[k] + out_trace[k] * 0.05 + out_px[k] + out_py[k]) * 100.0) as i64;
    }
    println!("{}", chk);
}
