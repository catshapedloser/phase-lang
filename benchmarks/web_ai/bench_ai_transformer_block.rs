const SEQ: usize = 128;
const D_MODEL: usize = 256;
const N_HEADS: usize = 8;
const HEAD_DIM: usize = 32;
const HALF_DIM: usize = 16;
const D_FF: usize = 512;
const N_LAYERS: usize = 2;
const LN_10000: f64 = 9.210340371976184;

fn qkv_proj_phase(
    x: &[f64],
    x_norm: &mut [f64],
    q: &mut [f64],
    k: &mut [f64],
    v: &mut [f64],
    w_norm_attn: &[f64],
    wq: &[f64],
    wk: &[f64],
    wv: &[f64],
) {
    let inv_d_model = 1.0 / 256.0;
    for t in 0..SEQ {
        let t_off = t * D_MODEL;
        let mut ss = 0.0;
        for j in 0..D_MODEL {
            let xv = x[t_off + j];
            ss += xv * xv;
        }
        let inv_rms = 1.0 / (ss * inv_d_model + 0.00001).sqrt();
        for j in 0..D_MODEL {
            x_norm[t_off + j] = x[t_off + j] * inv_rms * w_norm_attn[j];
        }
        for o in 0..D_MODEL {
            let w_off = o * D_MODEL;
            let mut acc_q = 0.0;
            let mut acc_k = 0.0;
            let mut acc_v = 0.0;
            for j in 0..D_MODEL {
                let xj = x_norm[t_off + j];
                acc_q += xj * wq[w_off + j];
                acc_k += xj * wk[w_off + j];
                acc_v += xj * wv[w_off + j];
            }
            q[t_off + o] = acc_q;
            k[t_off + o] = acc_k;
            v[t_off + o] = acc_v;
        }
    }
}

fn rope_phase(q: &mut [f64], k: &mut [f64], rope_cos: &[f64], rope_sin: &[f64]) {
    for t in 0..SEQ {
        let t_off = t * D_MODEL;
        let r_off = t * HALF_DIM;
        for h in 0..N_HEADS {
            let base = t_off + h * HEAD_DIM;
            for p in 0..HALF_DIM {
                let c = rope_cos[r_off + p];
                let s = rope_sin[r_off + p];
                let idx0 = base + p * 2;
                let idx1 = idx0 + 1;
                let q0 = q[idx0];
                let q1 = q[idx1];
                q[idx0] = q0 * c - q1 * s;
                q[idx1] = q0 * s + q1 * c;
                let k0 = k[idx0];
                let k1 = k[idx1];
                k[idx0] = k0 * c - k1 * s;
                k[idx1] = k0 * s + k1 * c;
            }
        }
    }
}

fn attention_phase(q: &[f64], k: &[f64], v: &[f64], attn_out: &mut [f64], scale_attn: f64) {
    for th in 0..(SEQ * N_HEADS) {
        let t = th / N_HEADS;
        let h = th % N_HEADS;
        let h_off = h * HEAD_DIM;
        let out_base = th * HEAD_DIM;
        let q_base = t * D_MODEL + h_off;
        for d in 0..HEAD_DIM {
            attn_out[out_base + d] = 0.0;
        }
        let mut m = -1.0e30_f64;
        let mut l = 0.0_f64;
        let s_end = t + 1;
        for s in 0..s_end {
            let k_base = s * D_MODEL + h_off;
            let mut dot = 0.0;
            for d in 0..HEAD_DIM {
                dot += q[q_base + d] * k[k_base + d];
            }
            let score = dot * scale_attn;
            if score > m {
                let alpha = (m - score).exp();
                l = l * alpha + 1.0;
                for d in 0..HEAD_DIM {
                    attn_out[out_base + d] = attn_out[out_base + d] * alpha + v[k_base + d];
                }
                m = score;
            } else {
                let w = (score - m).exp();
                l += w;
                for d in 0..HEAD_DIM {
                    attn_out[out_base + d] += w * v[k_base + d];
                }
            }
        }
        let inv_l = 1.0 / l;
        for d in 0..HEAD_DIM {
            attn_out[out_base + d] *= inv_l;
        }
    }
}

fn out_proj_ffn_phase(
    x: &mut [f64],
    x_norm: &mut [f64],
    attn_out: &[f64],
    hidden: &mut [f64],
    wo: &[f64],
    w_norm_ffn: &[f64],
    w_gate: &[f64],
    w_up: &[f64],
    w_down: &[f64],
) {
    let inv_d_model = 1.0 / 256.0;
    for t in 0..SEQ {
        let t_off = t * D_MODEL;
        let h_off = t * D_FF;
        for o in 0..D_MODEL {
            let w_off = o * D_MODEL;
            let mut acc_o = 0.0;
            for j in 0..D_MODEL {
                acc_o += attn_out[t_off + j] * wo[w_off + j];
            }
            x[t_off + o] += acc_o;
        }
        let mut ss = 0.0;
        for j in 0..D_MODEL {
            let xv = x[t_off + j];
            ss += xv * xv;
        }
        let inv_rms = 1.0 / (ss * inv_d_model + 0.00001).sqrt();
        for j in 0..D_MODEL {
            x_norm[t_off + j] = x[t_off + j] * inv_rms * w_norm_ffn[j];
        }
        for o in 0..D_FF {
            let w_off = o * D_MODEL;
            let mut acc_g = 0.0;
            let mut acc_u = 0.0;
            for j in 0..D_MODEL {
                let xj = x_norm[t_off + j];
                acc_g += xj * w_gate[w_off + j];
                acc_u += xj * w_up[w_off + j];
            }
            let silu_g = acc_g / (1.0 + (-acc_g).exp());
            hidden[h_off + o] = silu_g * acc_u;
        }
        for o in 0..D_MODEL {
            let w_off = o * D_FF;
            let mut acc_d = 0.0;
            for j in 0..D_FF {
                acc_d += hidden[h_off + j] * w_down[w_off + j];
            }
            x[t_off + o] += acc_d;
        }
    }
}

fn main() {
    let mut x = vec![0.0_f64; SEQ * D_MODEL];
    let mut x_norm = vec![0.0_f64; SEQ * D_MODEL];
    let mut q = vec![0.0_f64; SEQ * D_MODEL];
    let mut k = vec![0.0_f64; SEQ * D_MODEL];
    let mut v = vec![0.0_f64; SEQ * D_MODEL];
    let mut attn_out = vec![0.0_f64; SEQ * D_MODEL];
    let mut hidden = vec![0.0_f64; SEQ * D_FF];

    let mut w_norm_attn = vec![0.0_f64; D_MODEL];
    let mut w_norm_ffn = vec![0.0_f64; D_MODEL];
    let mut wq = vec![0.0_f64; D_MODEL * D_MODEL];
    let mut wk = vec![0.0_f64; D_MODEL * D_MODEL];
    let mut wv = vec![0.0_f64; D_MODEL * D_MODEL];
    let mut wo = vec![0.0_f64; D_MODEL * D_MODEL];
    let mut w_gate = vec![0.0_f64; D_FF * D_MODEL];
    let mut w_up = vec![0.0_f64; D_FF * D_MODEL];
    let mut w_down = vec![0.0_f64; D_MODEL * D_FF];
    let mut rope_cos = vec![0.0_f64; SEQ * HALF_DIM];
    let mut rope_sin = vec![0.0_f64; SEQ * HALF_DIM];

    for i in 0..(SEQ * D_MODEL) {
        x[i] = (((i * 17 + 13) % 251) as f64 - 125.0) * 0.008;
    }
    for d in 0..D_MODEL {
        w_norm_attn[d] = 0.9 + (d % 23) as f64 * 0.01;
        w_norm_ffn[d] = 0.85 + (d % 29) as f64 * 0.01;
    }
    for o in 0..D_MODEL {
        for j in 0..D_MODEL {
            let idx = o * D_MODEL + j;
            wq[idx] = (((o * 13 + j * 7 + 3) % 31) as f64 - 15.0) * 0.004;
            wk[idx] = (((o * 11 + j * 19 + 5) % 31) as f64 - 15.0) * 0.004;
            wv[idx] = (((o * 23 + j * 5 + 7) % 31) as f64 - 15.0) * 0.004;
            wo[idx] = (((o * 29 + j * 17 + 11) % 31) as f64 - 15.0) * 0.004;
        }
    }
    for o in 0..D_FF {
        for j in 0..D_MODEL {
            let idx = o * D_MODEL + j;
            w_gate[idx] = (((o * 31 + j * 13 + 1) % 31) as f64 - 15.0) * 0.004;
            w_up[idx] = (((o * 17 + j * 29 + 2) % 31) as f64 - 15.0) * 0.004;
        }
    }
    for o in 0..D_MODEL {
        for j in 0..D_FF {
            let idx = o * D_FF + j;
            w_down[idx] = (((o * 19 + j * 37 + 4) % 31) as f64 - 15.0) * 0.0028;
        }
    }
    for t in 0..SEQ {
        for p in 0..HALF_DIM {
            let freq = (-((2.0 * p as f64) / 32.0) * LN_10000).exp();
            let angle = t as f64 * freq;
            rope_cos[t * HALF_DIM + p] = angle.cos();
            rope_sin[t * HALF_DIM + p] = angle.sin();
        }
    }

    let scale_attn = 1.0 / 32.0_f64.sqrt();
    for _layer in 0..N_LAYERS {
        qkv_proj_phase(&x, &mut x_norm, &mut q, &mut k, &mut v, &w_norm_attn, &wq, &wk, &wv);
        rope_phase(&mut q, &mut k, &rope_cos, &rope_sin);
        attention_phase(&q, &k, &v, &mut attn_out, scale_attn);
        out_proj_ffn_phase(&mut x, &mut x_norm, &attn_out, &mut hidden, &wo, &w_norm_ffn, &w_gate, &w_up, &w_down);
    }

    let mut sum = 0.0;
    for i in 0..(SEQ * D_MODEL) {
        sum += x[i] * (1.0 + (i % 7) as f64 * 0.125);
    }
    println!("{}", (sum * 1000.0) as i64);
}
