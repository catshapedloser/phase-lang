const T_COUNT: usize = 512;
const D_MODEL: usize = 128;
const D_FF: usize = 256;
const N_LAYERS: usize = 2;

fn bitnet_ffn_layer(
    x: &mut [f64],
    x_norm: &mut [f64],
    hidden: &mut [f64],
    gamma: &[f64],
    w_gate: &[i8],
    w_up: &[i8],
    w_down: &[i8],
    scale_up: f64,
    scale_down: f64,
) {
    let inv_d_model = 1.0 / (D_MODEL as f64);
    for t in 0..T_COUNT {
        let x_row = &mut x[t * D_MODEL..(t + 1) * D_MODEL];
        let xn_row = &mut x_norm[t * D_MODEL..(t + 1) * D_MODEL];
        let h_row = &mut hidden[t * D_FF..(t + 1) * D_FF];

        let mut ss = 0.0f64;
        for j in 0..D_MODEL {
            let v = x_row[j];
            ss += v * v;
        }
        let inv_rms = 1.0 / (ss * inv_d_model + 0.00001).sqrt();
        for j in 0..D_MODEL {
            xn_row[j] = x_row[j] * inv_rms * gamma[j];
        }
        for o in 0..D_FF {
            let wg_row = &w_gate[o * D_MODEL..(o + 1) * D_MODEL];
            let wu_row = &w_up[o * D_MODEL..(o + 1) * D_MODEL];
            let mut acc_g = 0.0f64;
            let mut acc_u = 0.0f64;
            for k in 0..D_MODEL {
                let xk = xn_row[k];
                acc_g += xk * (wg_row[k] as f64);
                acc_u += xk * (wu_row[k] as f64);
            }
            let g = acc_g * scale_up;
            let u = acc_u * scale_up;
            let silu_g = g / (1.0 + (-g).exp());
            h_row[o] = silu_g * u;
        }
        for j in 0..D_MODEL {
            let wd_row = &w_down[j * D_FF..(j + 1) * D_FF];
            let mut acc_d = 0.0f64;
            for o in 0..D_FF {
                acc_d += h_row[o] * (wd_row[o] as f64);
            }
            x_row[j] += acc_d * scale_down;
        }
    }
}

fn main() {
    let mut x = vec![0.0f64; T_COUNT * D_MODEL];
    let mut x_norm = vec![0.0f64; T_COUNT * D_MODEL];
    let mut hidden = vec![0.0f64; T_COUNT * D_FF];
    let mut gamma = vec![0.0f64; D_MODEL];
    let mut w_gate = vec![0i8; D_FF * D_MODEL];
    let mut w_up = vec![0i8; D_FF * D_MODEL];
    let mut w_down = vec![0i8; D_MODEL * D_FF];

    for i in 0..(T_COUNT * D_MODEL) {
        x[i] = (((i * 17 + 13) % 251) as f64 - 125.0) * 0.008;
    }
    for j in 0..D_MODEL {
        gamma[j] = 0.85 + ((j % 31) as f64) * 0.01;
    }
    for o in 0..D_FF {
        for k in 0..D_MODEL {
            let vg = (o * 31 + k * 17 + (o % 7) * (k % 5) + 1) % 3;
            let vu = (o * 23 + k * 29 + (o % 11) * (k % 7) + 2) % 3;
            w_gate[o * D_MODEL + k] = (vg as i8) - 1;
            w_up[o * D_MODEL + k] = (vu as i8) - 1;
        }
    }
    for j in 0..D_MODEL {
        for o in 0..D_FF {
            let vd = (j * 19 + o * 37 + (j % 13) * (o % 5)) % 3;
            w_down[j * D_FF + o] = (vd as i8) - 1;
        }
    }

    let scale_up = 1.0 / (D_MODEL as f64).sqrt();
    let scale_down = 1.0 / (D_FF as f64).sqrt();

    for _ in 0..N_LAYERS {
        bitnet_ffn_layer(
            &mut x,
            &mut x_norm,
            &mut hidden,
            &gamma,
            &w_gate,
            &w_up,
            &w_down,
            scale_up,
            scale_down,
        );
    }

    let mut sum = 0.0f64;
    for i in 0..(T_COUNT * D_MODEL) {
        sum += x[i] * (1.0 + ((i % 7) as f64) * 0.125);
    }
    println!("{}", (sum * 1000.0) as i64);
}
