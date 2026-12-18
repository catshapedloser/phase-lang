#[inline(always)]
fn clamp01(x: f64) -> f64 {
    let a = if x < 0.0 { 0.0 } else { x };
    if a > 1.0 { 1.0 } else { a }
}

#[inline(always)]
fn fmax2(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

#[inline(always)]
fn fmin2(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

#[inline(always)]
fn fabs_f64(x: f64) -> f64 {
    if x < 0.0 { -x } else { x }
}

#[inline(always)]
fn smin_poly(a: f64, b: f64, k: f64) -> f64 {
    let diff = fabs_f64(a - b);
    let h = fmax2(k - diff, 0.0) / k;
    fmin2(a, b) - h * h * k * 0.25
}

#[inline(always)]
fn sd_sphere(px: f64, py: f64, pz: f64, cx: f64, cy: f64, cz: f64, r: f64) -> f64 {
    let dx = px - cx;
    let dy = py - cy;
    let dz = pz - cz;
    (dx * dx + dy * dy + dz * dz).sqrt() - r
}

#[inline(always)]
fn sd_torus(px: f64, py: f64, pz: f64, r_maj: f64, r_min: f64) -> f64 {
    let qx = (px * px + pz * pz).sqrt() - r_maj;
    (qx * qx + py * py).sqrt() - r_min
}

#[inline(always)]
fn map_obj(px: f64, py: f64, pz: f64) -> f64 {
    let d_core = sd_sphere(px, py, pz, 0.0, 0.15, 0.0, 0.78);
    let ty = (py - 0.15) * 0.8660254 - pz * 0.5;
    let tz = (py - 0.15) * 0.5 + pz * 0.8660254;
    let d_torus = sd_torus(px, ty, tz, 1.15, 0.24);
    smin_poly(d_core, d_torus, 0.36)
}

#[inline(always)]
fn map_scene(px: f64, py: f64, pz: f64) -> f64 {
    let d_plane = py + 1.0;
    let d_obj = map_obj(px, py, pz);
    fmin2(d_plane, d_obj)
}

#[inline(always)]
fn aces_tonemap(x: f64) -> f64 {
    let num = x * (2.51 * x + 0.03);
    let den = x * (2.43 * x + 0.59) + 0.14;
    clamp01(num / den)
}

fn main() {
    let w: usize = 512;
    let h: usize = 512;
    let max_steps: usize = 20;
    let shadow_steps: usize = 5;

    let ro_x: f64 = 0.0;
    let ro_y: f64 = 1.05;
    let ro_z: f64 = -3.45;

    let f_len: f64 = (1.00f64 * 1.00 + 3.45 * 3.45).sqrt();
    let fw_y: f64 = -1.00 / f_len;
    let fw_z: f64 = 3.45 / f_len;
    let up_y: f64 = fw_z;
    let up_z: f64 = -fw_y;

    let l_len: f64 = (0.60f64 * 0.60 + 0.85 * 0.85 + 0.55 * 0.55).sqrt();
    let lx: f64 = 0.60 / l_len;
    let ly: f64 = 0.85 / l_len;
    let lz: f64 = -0.55 / l_len;

    let mut row_chk = vec![0i64; h];

    for py in 0..h {
        let v = 1.0 - (((py as f64) + 0.5) / 512.0) * 2.0;
        let mut line_sum: i64 = 0;

        for px in 0..w {
            let u = (((px as f64) + 0.5) / 512.0) * 2.0 - 1.0;

            let rx_raw = u;
            let ry_raw = v * up_y + 1.65 * fw_y;
            let rz_raw = v * up_z + 1.65 * fw_z;
            let r_inv = 1.0 / (rx_raw * rx_raw + ry_raw * ry_raw + rz_raw * rz_raw).sqrt();
            let rdx = rx_raw * r_inv;
            let rdy = ry_raw * r_inv;
            let rdz = rz_raw * r_inv;

            let mut t: f64 = 0.8;
            let mut hit: i64 = 0;
            let mut step: usize = 0;
            while step < max_steps {
                let d = map_scene(ro_x + rdx * t, ro_y + rdy * t, ro_z + rdz * t);
                if d < 0.003 {
                    hit = 1;
                    step = max_steps;
                } else {
                    t += d;
                    if t > 11.0 {
                        step = max_steps;
                    } else {
                        step += 1;
                    }
                }
            }

            let sky_t = clamp01(rdy * 0.5 + 0.5);
            let sky_r = 0.58 * (1.0 - sky_t) + 0.06 * sky_t;
            let sky_g = 0.68 * (1.0 - sky_t) + 0.14 * sky_t;
            let sky_b = 0.86 * (1.0 - sky_t) + 0.34 * sky_t;

            let mut col_r = sky_r;
            let mut col_g = sky_g;
            let mut col_b = sky_b;

            if hit == 1 {
                let hx = ro_x + rdx * t;
                let hy = ro_y + rdy * t;
                let hz = ro_z + rdz * t;

                let eps = 0.0015;
                let d1 = map_scene(hx + eps, hy - eps, hz - eps);
                let d2 = map_scene(hx - eps, hy - eps, hz + eps);
                let d3 = map_scene(hx - eps, hy + eps, hz - eps);
                let d4 = map_scene(hx + eps, hy + eps, hz + eps);
                let nx_r = d1 - d2 - d3 + d4;
                let ny_r = -d1 - d2 + d3 + d4;
                let nz_r = -d1 + d2 - d3 + d4;
                let n_inv = 1.0 / (nx_r * nx_r + ny_r * ny_r + nz_r * nz_r + 1e-12).sqrt();
                let nx = nx_r * n_inv;
                let ny = ny_r * n_inv;
                let nz = nz_r * n_inv;

                let mut sh: f64 = 1.0;
                let mut st: f64 = 0.06;
                let mut s_step: usize = 0;
                while s_step < shadow_steps {
                    let sh_d = map_scene(hx + lx * st, hy + ly * st, hz + lz * st);
                    if sh_d < 0.002 {
                        sh = 0.0;
                        s_step = shadow_steps;
                    } else {
                        let pen = 10.0 * sh_d / st;
                        sh = fmin2(sh, pen);
                        st += fmax2(sh_d, 0.08);
                        if st > 4.5 {
                            s_step = shadow_steps;
                        } else {
                            s_step += 1;
                        }
                    }
                }
                sh = clamp01(sh);

                let ao1 = 0.10;
                let ao2 = 0.28;
                let occ1 = ao1 - map_scene(hx + nx * ao1, hy + ny * ao1, hz + nz * ao1);
                let occ2 = ao2 - map_scene(hx + nx * ao2, hy + ny * ao2, hz + nz * ao2);
                let ao = clamp01(1.0 - 2.4 * (occ1 + 0.65 * occ2));

                let d_pl = hy + 1.0;
                let d_ob = map_obj(hx, hy, hz);
                let (alb_r, alb_g, alb_b, spec_pow) = if d_pl < d_ob + 0.002 {
                    let cx = if hx >= 0.0 { (hx * 1.25) as i64 } else { ((hx * 1.25) as i64) - 1 };
                    let cz = if hz >= 0.0 { (hz * 1.25) as i64 } else { ((hz * 1.25) as i64) - 1 };
                    if ((cx + cz) & 1) == 0 {
                        (0.34, 0.37, 0.43, 0.12)
                    } else {
                        (0.17, 0.19, 0.24, 0.12)
                    }
                } else {
                    let blend_k = clamp01(hy * 0.55 + 0.45);
                    (
                        0.08 * (1.0 - blend_k) + 0.96 * blend_k,
                        0.54 * (1.0 - blend_k) + 0.38 * blend_k,
                        0.72 * (1.0 - blend_k) + 0.14 * blend_k,
                        0.65,
                    )
                };

                let ndotl = clamp01(nx * lx + ny * ly + nz * lz);
                let hfx = lx - rdx;
                let hfy = ly - rdy;
                let hfz = lz - rdz;
                let hf_inv = 1.0 / (hfx * hfx + hfy * hfy + hfz * hfz + 1e-12).sqrt();
                let ndoth = clamp01(nx * hfx * hf_inv + ny * hfy * hf_inv + nz * hfz * hf_inv);
                let s2 = ndoth * ndoth;
                let s4 = s2 * s2;
                let s8 = s4 * s4;
                let s16 = s8 * s8;
                let spec = s16 * s16 * spec_pow * sh;

                let sky_fill = clamp01(0.5 + 0.5 * ny) * ao;
                let bounce = clamp01(-ny) * ao * 0.25;
                let ndotv = clamp01(-(nx * rdx + ny * rdy + nz * rdz));
                let f1 = 1.0 - ndotv;
                let fresnel = f1 * f1 * f1 * ao * 0.35;

                let lit_r = alb_r * (1.65 * ndotl * sh + 0.32 * sky_fill + 0.28 * bounce) + spec * 1.15 + fresnel * 0.35;
                let lit_g = alb_g * (1.55 * ndotl * sh + 0.42 * sky_fill + 0.22 * bounce) + spec * 1.08 + fresnel * 0.55;
                let lit_b = alb_b * (1.38 * ndotl * sh + 0.64 * sky_fill + 0.18 * bounce) + spec * 0.95 + fresnel * 0.78;

                let fog = clamp01((t - 2.2) / 7.5);
                let fog2 = fog * fog;
                col_r = lit_r * (1.0 - fog2) + sky_r * fog2;
                col_g = lit_g * (1.0 - fog2) + sky_g * fog2;
                col_b = lit_b * (1.0 - fog2) + sky_b * fog2;
            }

            let tr = aces_tonemap(col_r).sqrt();
            let tg = aces_tonemap(col_g).sqrt();
            let tb = aces_tonemap(col_b).sqrt();

            let r8 = (tr * 255.0) as i64;
            let g8 = (tg * 255.0) as i64;
            let b8 = (tb * 255.0) as i64;
            line_sum += r8 * 3 + g8 * 5 + b8 * 7;
        }
        row_chk[py] = line_sum;
    }

    let total_chk: i64 = row_chk.iter().sum();
    println!("{}", total_chk);
}
