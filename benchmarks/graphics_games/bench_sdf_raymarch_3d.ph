// 3D Signed Distance Field (SDF) Raymarcher (512x512 = 262,144 pixels)
// Smooth-union CSG sculpture (core sphere + tilted torus + studio floor),
// analytical tetrahedron surface normals, soft shadows, ambient occlusion,
// sky/fog blending, and ACES-like filmic tone mapping.
// Uses Phase zero-GC `region` arena + `par for` across scanlines with zero-trap BCE.

fn clamp01(x: f64) -> f64 {
    let a: f64 = if x < 0.0 { 0.0 } else { x };
    return if a > 1.0 { 1.0 } else { a };
}

fn fmax2(a: f64, b: f64) -> f64 {
    return if a > b { a } else { b };
}

fn fmin2(a: f64, b: f64) -> f64 {
    return if a < b { a } else { b };
}

fn fabs_f64(x: f64) -> f64 {
    return if x < 0.0 { -x } else { x };
}

fn smin_poly(a: f64, b: f64, k: f64) -> f64 {
    let diff: f64 = fabs_f64(a - b);
    let h: f64 = fmax2(k - diff, 0.0) / k;
    return fmin2(a, b) - h * h * k * 0.25;
}

fn sd_sphere(px: f64, py: f64, pz: f64, cx: f64, cy: f64, cz: f64, r: f64) -> f64 {
    let dx: f64 = px - cx;
    let dy: f64 = py - cy;
    let dz: f64 = pz - cz;
    return sqrt(dx * dx + dy * dy + dz * dz) - r;
}

fn sd_torus(px: f64, py: f64, pz: f64, r_maj: f64, r_min: f64) -> f64 {
    let qx: f64 = sqrt(px * px + pz * pz) - r_maj;
    return sqrt(qx * qx + py * py) - r_min;
}

fn map_obj(px: f64, py: f64, pz: f64) -> f64 {
    // Smooth-union CSG sculpture: central sphere + tilted torus
    let d_core: f64 = sd_sphere(px, py, pz, 0.0, 0.15, 0.0, 0.78);
    let ty: f64 = (py - 0.15) * 0.8660254 - pz * 0.5;
    let tz: f64 = (py - 0.15) * 0.5 + pz * 0.8660254;
    let d_torus: f64 = sd_torus(px, ty, tz, 1.15, 0.24);
    return smin_poly(d_core, d_torus, 0.36);
}

fn map_scene(px: f64, py: f64, pz: f64) -> f64 {
    let d_plane: f64 = py + 1.0;
    let d_obj: f64 = map_obj(px, py, pz);
    return fmin2(d_plane, d_obj);
}

fn aces_tonemap(x: f64) -> f64 {
    let num: f64 = x * (2.51 * x + 0.03);
    let den: f64 = x * (2.43 * x + 0.59) + 0.14;
    return clamp01(num / den);
}

fn main() -> i32 {
    let w: usize = 512;
    let h: usize = 512;
    let max_steps: usize = 20;
    let shadow_steps: usize = 5;

    // Camera at (0.0, 1.05, -3.45) looking at (0.0, 0.05, 0.0)
    let ro_x: f64 = 0.0;
    let ro_y: f64 = 1.05;
    let ro_z: f64 = -3.45;

    let f_len: f64 = sqrt(1.00 * 1.00 + 3.45 * 3.45);
    let fw_y: f64 = -1.00 / f_len;
    let fw_z: f64 = 3.45 / f_len;
    let up_y: f64 = fw_z;
    let up_z: f64 = -fw_y;

    let l_len: f64 = sqrt(0.60 * 0.60 + 0.85 * 0.85 + 0.55 * 0.55);
    let lx: f64 = 0.60 / l_len;
    let ly: f64 = 0.85 / l_len;
    let lz: f64 = -0.55 / l_len;

    region r {
        let mut row_chk: &mut [i64] = alloc<i64>(h) in r;

        par for py in 0..h {
            let v: f64 = 1.0 - (((py as f64) + 0.5) / 512.0) * 2.0;
            let mut line_sum: i64 = 0;

            for px in 0..w {
                let u: f64 = (((px as f64) + 0.5) / 512.0) * 2.0 - 1.0;

                let rx_raw: f64 = u;
                let ry_raw: f64 = v * up_y + 1.65 * fw_y;
                let rz_raw: f64 = v * up_z + 1.65 * fw_z;
                let r_inv: f64 = 1.0 / sqrt(rx_raw * rx_raw + ry_raw * ry_raw + rz_raw * rz_raw);
                let rdx: f64 = rx_raw * r_inv;
                let rdy: f64 = ry_raw * r_inv;
                let rdz: f64 = rz_raw * r_inv;

                // Primary raymarch
                let mut t: f64 = 0.8;
                let mut hit: i64 = 0;
                let mut step: usize = 0;
                while step < max_steps {
                    let pos_x: f64 = ro_x + rdx * t;
                    let pos_y: f64 = ro_y + rdy * t;
                    let pos_z: f64 = ro_z + rdz * t;
                    let d: f64 = map_scene(pos_x, pos_y, pos_z);
                    if d < 0.003 {
                        hit = 1;
                        step = max_steps;
                    } else {
                        t = t + d;
                        if t > 11.0 {
                            step = max_steps;
                        } else {
                            step = step + 1;
                        }
                    }
                }

                // Sky gradient background
                let sky_t: f64 = clamp01(rdy * 0.5 + 0.5);
                let sky_r: f64 = 0.58 * (1.0 - sky_t) + 0.06 * sky_t;
                let sky_g: f64 = 0.68 * (1.0 - sky_t) + 0.14 * sky_t;
                let sky_b: f64 = 0.86 * (1.0 - sky_t) + 0.34 * sky_t;

                let mut col_r: f64 = sky_r;
                let mut col_g: f64 = sky_g;
                let mut col_b: f64 = sky_b;

                if hit == 1 {
                    let hx: f64 = ro_x + rdx * t;
                    let hy: f64 = ro_y + rdy * t;
                    let hz: f64 = ro_z + rdz * t;

                    // Analytical tetrahedron gradient surface normal
                    let eps: f64 = 0.0015;
                    let d1: f64 = map_scene(hx + eps, hy - eps, hz - eps);
                    let d2: f64 = map_scene(hx - eps, hy - eps, hz + eps);
                    let d3: f64 = map_scene(hx - eps, hy + eps, hz - eps);
                    let d4: f64 = map_scene(hx + eps, hy + eps, hz + eps);
                    let nx_r: f64 = d1 - d2 - d3 + d4;
                    let ny_r: f64 = -d1 - d2 + d3 + d4;
                    let nz_r: f64 = -d1 + d2 - d3 + d4;
                    let n_inv: f64 = 1.0 / sqrt(nx_r * nx_r + ny_r * ny_r + nz_r * nz_r + 1e-12);
                    let nx: f64 = nx_r * n_inv;
                    let ny: f64 = ny_r * n_inv;
                    let nz: f64 = nz_r * n_inv;

                    // Soft shadow raymarch
                    let mut sh: f64 = 1.0;
                    let mut st: f64 = 0.06;
                    let mut s_step: usize = 0;
                    while s_step < shadow_steps {
                        let sh_d: f64 = map_scene(hx + lx * st, hy + ly * st, hz + lz * st);
                        if sh_d < 0.002 {
                            sh = 0.0;
                            s_step = shadow_steps;
                        } else {
                            let pen: f64 = 10.0 * sh_d / st;
                            sh = fmin2(sh, pen);
                            st = st + fmax2(sh_d, 0.08);
                            if st > 4.5 {
                                s_step = shadow_steps;
                            } else {
                                s_step = s_step + 1;
                            }
                        }
                    }
                    sh = clamp01(sh);

                    // 2-tap Ambient Occlusion
                    let ao1: f64 = 0.10;
                    let ao2: f64 = 0.28;
                    let occ1: f64 = ao1 - map_scene(hx + nx * ao1, hy + ny * ao1, hz + nz * ao1);
                    let occ2: f64 = ao2 - map_scene(hx + nx * ao2, hy + ny * ao2, hz + nz * ao2);
                    let ao: f64 = clamp01(1.0 - 2.4 * (occ1 + 0.65 * occ2));

                    // Material albedo: studio checkerboard floor vs teal-amber CSG sculpture
                    let d_pl: f64 = hy + 1.0;
                    let d_ob: f64 = map_obj(hx, hy, hz);
                    let mut alb_r: f64 = 0.0;
                    let mut alb_g: f64 = 0.0;
                    let mut alb_b: f64 = 0.0;
                    let mut spec_pow: f64 = 0.45;
                    if d_pl < d_ob + 0.002 {
                        let cx: i64 = if hx >= 0.0 { (hx * 1.25) as i64 } else { ((hx * 1.25) as i64) - 1 };
                        let cz: i64 = if hz >= 0.0 { (hz * 1.25) as i64 } else { ((hz * 1.25) as i64) - 1 };
                        let chk_tile: i64 = (cx + cz) & 1;
                        if chk_tile == 0 {
                            alb_r = 0.34;
                            alb_g = 0.37;
                            alb_b = 0.43;
                        } else {
                            alb_r = 0.17;
                            alb_g = 0.19;
                            alb_b = 0.24;
                        }
                        spec_pow = 0.12;
                    } else {
                        let blend_k: f64 = clamp01(hy * 0.55 + 0.45);
                        alb_r = 0.08 * (1.0 - blend_k) + 0.96 * blend_k;
                        alb_g = 0.54 * (1.0 - blend_k) + 0.38 * blend_k;
                        alb_b = 0.72 * (1.0 - blend_k) + 0.14 * blend_k;
                        spec_pow = 0.65;
                    }

                    // Lighting: key sun + Blinn-Phong specular + sky fill + bounce + Fresnel rim
                    let ndotl: f64 = clamp01(nx * lx + ny * ly + nz * lz);
                    let hfx: f64 = lx - rdx;
                    let hfy: f64 = ly - rdy;
                    let hfz: f64 = lz - rdz;
                    let hf_inv: f64 = 1.0 / sqrt(hfx * hfx + hfy * hfy + hfz * hfz + 1e-12);
                    let ndoth: f64 = clamp01(nx * hfx * hf_inv + ny * hfy * hf_inv + nz * hfz * hf_inv);
                    let s2: f64 = ndoth * ndoth;
                    let s4: f64 = s2 * s2;
                    let s8: f64 = s4 * s4;
                    let s16: f64 = s8 * s8;
                    let spec: f64 = s16 * s16 * spec_pow * sh;

                    let sky_fill: f64 = clamp01(0.5 + 0.5 * ny) * ao;
                    let bounce: f64 = clamp01(-ny) * ao * 0.25;
                    let ndotv: f64 = clamp01(-(nx * rdx + ny * rdy + nz * rdz));
                    let f1: f64 = 1.0 - ndotv;
                    let fresnel: f64 = f1 * f1 * f1 * ao * 0.35;

                    let lit_r: f64 = alb_r * (1.65 * ndotl * sh + 0.32 * sky_fill + 0.28 * bounce) + spec * 1.15 + fresnel * 0.35;
                    let lit_g: f64 = alb_g * (1.55 * ndotl * sh + 0.42 * sky_fill + 0.22 * bounce) + spec * 1.08 + fresnel * 0.55;
                    let lit_b: f64 = alb_b * (1.38 * ndotl * sh + 0.64 * sky_fill + 0.18 * bounce) + spec * 0.95 + fresnel * 0.78;

                    // Distance fog
                    let fog: f64 = clamp01((t - 2.2) / 7.5);
                    let fog2: f64 = fog * fog;
                    col_r = lit_r * (1.0 - fog2) + sky_r * fog2;
                    col_g = lit_g * (1.0 - fog2) + sky_g * fog2;
                    col_b = lit_b * (1.0 - fog2) + sky_b * fog2;
                }

                // ACES-like filmic tone mapping + sqrt gamma
                let tr: f64 = sqrt(aces_tonemap(col_r));
                let tg: f64 = sqrt(aces_tonemap(col_g));
                let tb: f64 = sqrt(aces_tonemap(col_b));

                let r8: i64 = (tr * 255.0) as i64;
                let g8: i64 = (tg * 255.0) as i64;
                let b8: i64 = (tb * 255.0) as i64;
                line_sum = line_sum + r8 * 3 + g8 * 5 + b8 * 7;
            }
            row_chk[py] = line_sum;
        }

        let mut total_chk: i64 = 0;
        for py in 0..h {
            total_chk = total_chk + row_chk[py];
        }
        print_i64(total_chk);
    }
    return 0;
}
