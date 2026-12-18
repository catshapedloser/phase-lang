fn run_transformer_fused(
    x: &[f32],
    gate: &[f32],
    up: &[f32],
    gamma: &[f32],
    out: &mut [f32],
    seq_len: usize,
    d_model: usize,
    layers: usize,
) {
    let inv_d = 1.0f32 / (d_model as f32);
    for layer in 0..layers {
        let lscale = 1.0f32 + ((layer as f32) * 0.01f32);
        for row in 0..seq_len {
            let base = row * d_model;
            let mut ss = 0.0f32;
            for c in 0..d_model {
                let v = x[base + c];
                ss += v * v;
            }
            let inv_rms = 1.0f32 / (ss * inv_d + 0.00001f32).sqrt();
            for c in 0..d_model {
                let xv = x[base + c];
                let xn = xv * inv_rms * gamma[c] * lscale;
                let g = gate[base + c] + xn * 0.25f32;
                let ag = if g >= 0.0f32 { g } else { -g };
                let silu_g = g / (1.0f32 + ag);
                out[base + c] = xv + silu_g * up[base + c];
            }
        }
    }
}

fn main() {
    let seq_len: usize = 2048;
    let d_model: usize = 1024;
    let total = seq_len * d_model;
    let mut x = vec![0.0f32; total];
    let mut gate = vec![0.0f32; total];
    let mut up = vec![0.0f32; total];
    let mut gamma = vec![0.0f32; d_model];
    let mut out = vec![0.0f32; total];

    for c in 0..d_model {
        gamma[c] = 0.8f32 + ((c & 31) as f32) * 0.0125f32;
    }
    for i in 0..total {
        let k = (i & 255) as f32;
        x[i] = (k - 128.0f32) * 0.015625f32;
        gate[i] = (((i & 127) as f32) - 64.0f32) * 0.015625f32;
        up[i] = (((i & 63) as f32) - 32.0f32) * 0.03125f32;
    }

    run_transformer_fused(&x, &gate, &up, &gamma, &mut out, seq_len, d_model, 16);

    let mut acc: f64 = 0.0;
    for i in 0..total {
        if (i & 63) == 0 {
            acc += out[i] as f64;
        }
    }
    println!("{}", (acc * 1000.0) as i64);
}
