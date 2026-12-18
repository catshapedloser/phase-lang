// Robotics benchmark: 2M-pose Batch 6-DOF Forward Kinematics
// Uses Phase `par for` + `region` + polynomial sin/cos (exact parity across Phase/C/Rust).

fn fast_sin(x: f64) -> f64 {
    let x2: f64 = x * x;
    return x * (1.0 - x2 * (0.16666666666666666 - x2 * 0.008333333333333333));
}

fn fast_cos(x: f64) -> f64 {
    let x2: f64 = x * x;
    return 1.0 - x2 * (0.5 - x2 * 0.041666666666666664);
}

fn main() -> i32 {
    let n: usize = 2000000;
    region r {
        let mut out_x: &mut [f64] = alloc<f64>(n) in r;
        let mut out_y: &mut [f64] = alloc<f64>(n) in r;
        let mut out_z: &mut [f64] = alloc<f64>(n) in r;

        par for i in 0..n {
            let base: f64 = (((i % 1000) as f64) * 0.001) - 0.5;
            let q1: f64 = base;
            let q2: f64 = base * 0.8 + 0.1;
            let q3: f64 = base * 0.6 - 0.2;
            let q4: f64 = base * 0.5 + 0.15;
            let q5: f64 = base * 0.4 - 0.1;
            let q6: f64 = base * 0.3 + 0.05;

            let c1: f64 = fast_cos(q1);
            let s1: f64 = fast_sin(q1);
            let c2: f64 = fast_cos(q2);
            let s2: f64 = fast_sin(q2);
            let c23: f64 = fast_cos(q2 + q3);
            let s23: f64 = fast_sin(q2 + q3);
            let c4: f64 = fast_cos(q4);
            let s4: f64 = fast_sin(q4);
            let c5: f64 = fast_cos(q5);
            let s5: f64 = fast_sin(q5);
            let c6: f64 = fast_cos(q6);

            // Planar radial reach + wrist offset (6-DOF industrial arm kinematics)
            let r_arm: f64 = 0.425 * c2 + 0.392 * c23 + 0.094 * (c23 * c5 - s23 * s5 * c4);
            let z_arm: f64 = 0.089 + 0.425 * s2 + 0.392 * s23 + 0.094 * (s23 * c5 + c23 * s5 * c4);
            let wrist_lat: f64 = 0.109 + 0.082 * s4 * s5 + 0.015 * c6;

            out_x[i] = c1 * r_arm - s1 * wrist_lat;
            out_y[i] = s1 * r_arm + c1 * wrist_lat;
            out_z[i] = z_arm;
        }

        let mut chk: i64 = 0;
        let mut k: usize = 0;
        while k < n {
            chk = chk + (((out_x[k] + out_y[k] + out_z[k]) * 10000.0) as i64);
            k = k + 500;
        }
        print_i64(chk);
    }
    return 0;
}
