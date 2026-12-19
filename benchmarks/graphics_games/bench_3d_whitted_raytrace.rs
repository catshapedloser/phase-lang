#[inline(always)]
fn clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        return lo;
    }
    if x > hi {
        return hi;
    }
    x
}

#[inline(always)]
fn abs_f64(x: f64) -> f64 {
    if x < 0.0 { -x } else { x }
}

#[inline(always)]
fn lerp_f64(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

#[inline(always)]
fn aces_gamma(x: f64) -> f64 {
    let cx = if x > 0.0 { x } else { 0.0 };
    let num = cx * (2.51 * cx + 0.03);
    let den = cx * (2.43 * cx + 0.59) + 0.14;
    let mapped = clamp_f64(num / den, 0.0, 1.0);
    mapped.sqrt()
}

#[inline(always)]
fn hit_sphere(
    ox: f64, oy: f64, oz: f64,
    dx: f64, dy: f64, dz: f64,
    cx: f64, cy: f64, cz: f64,
    r: f64, t_max: f64,
) -> f64 {
    let ocx = ox - cx;
    let ocy = oy - cy;
    let ocz = oz - cz;
    let b = ocx * dx + ocy * dy + ocz * dz;
    let c = ocx * ocx + ocy * ocy + ocz * ocz - r * r;
    let disc = b * b - c;
    if disc <= 0.0 {
        return -1.0;
    }
    let sq = disc.sqrt();
    let t0 = -b - sq;
    if t0 > 0.001 && t0 < t_max {
        return t0;
    }
    let t1 = -b + sq;
    if t1 > 0.001 && t1 < t_max {
        return t1;
    }
    -1.0
}

#[inline(always)]
fn in_shadow(
    ox: f64, oy: f64, oz: f64,
    lx: f64, ly: f64, lz: f64,
    max_dist: f64,
) -> f64 {
    if hit_sphere(ox, oy, oz, lx, ly, lz, 0.05, 0.38, -0.55, 1.38, max_dist) > 0.0 {
        return 0.18;
    }
    if hit_sphere(ox, oy, oz, lx, ly, lz, -2.05, 0.05, 0.95, 1.05, max_dist) > 0.0 {
        return 0.58;
    }
    if hit_sphere(ox, oy, oz, lx, ly, lz, 2.10, -0.02, 0.55, 0.98, max_dist) > 0.0 {
        return 0.18;
    }
    1.0
}

#[inline(always)]
fn checker_dark(px: f64, pz: f64) -> i64 {
    let s = (px * 0.90).floor() + (pz * 0.90).floor();
    let half_s = (s * 0.5).floor();
    let rem = s - 2.0 * half_s;
    if rem < 0.5 { 1 } else { 0 }
}

#[inline(always)]
fn eval_sky_r(dx: f64, dy: f64, dz: f64) -> f64 {
    let t = clamp_f64(dy * 0.85 + 0.15, 0.0, 1.0);
    let hz = 1.0 - clamp_f64(abs_f64(dy) * 4.0, 0.0, 1.0);
    let hz2 = hz * hz;
    let ld = clamp_f64(dx * 0.52 + dy * 0.68 + dz * 0.51, 0.0, 1.0);
    let l2 = ld * ld;
    let l4 = l2 * l2;
    let l8 = l4 * l4;
    let l16 = l8 * l8;
    lerp_f64(0.10, 0.02, t) + 0.18 * hz2 + 0.42 * l16
}

#[inline(always)]
fn eval_sky_g(dx: f64, dy: f64, dz: f64) -> f64 {
    let t = clamp_f64(dy * 0.85 + 0.15, 0.0, 1.0);
    let hz = 1.0 - clamp_f64(abs_f64(dy) * 4.0, 0.0, 1.0);
    let hz2 = hz * hz;
    let ld = clamp_f64(dx * 0.52 + dy * 0.68 + dz * 0.51, 0.0, 1.0);
    let l2 = ld * ld;
    let l4 = l2 * l2;
    let l8 = l4 * l4;
    let l16 = l8 * l8;
    lerp_f64(0.13, 0.05, t) + 0.21 * hz2 + 0.36 * l16
}

#[inline(always)]
fn eval_sky_b(dx: f64, dy: f64, dz: f64) -> f64 {
    let t = clamp_f64(dy * 0.85 + 0.15, 0.0, 1.0);
    let hz = 1.0 - clamp_f64(abs_f64(dy) * 4.0, 0.0, 1.0);
    let hz2 = hz * hz;
    let ld = clamp_f64(dx * 0.52 + dy * 0.68 + dz * 0.51, 0.0, 1.0);
    let l2 = ld * ld;
    let l4 = l2 * l2;
    let l8 = l4 * l4;
    let l16 = l8 * l8;
    lerp_f64(0.22, 0.14, t) + 0.28 * hz2 + 0.30 * l16
}

fn render_whitted_raytrace(fb_r: &mut [u8], fb_g: &mut [u8], fb_b: &mut [u8]) {
    let floor_y = -1.0_f64;

    let cam_x = 0.0_f64;
    let cam_y = 1.05_f64;
    let cam_z = 5.20_f64;

    let fx_raw = 0.0 - cam_x;
    let fy_raw = 0.30 - cam_y;
    let fz_raw = -0.35 - cam_z;
    let inv_f = 1.0 / (fx_raw * fx_raw + fy_raw * fy_raw + fz_raw * fz_raw).sqrt();
    let fwd_x = fx_raw * inv_f;
    let fwd_y = fy_raw * inv_f;
    let fwd_z = fz_raw * inv_f;

    let inv_rx = 1.0 / (fwd_z * fwd_z + fwd_x * fwd_x).sqrt();
    let rgt_x = -fwd_z * inv_rx;
    let rgt_y = 0.0_f64;
    let rgt_z = fwd_x * inv_rx;

    let up_x = rgt_y * fwd_z - rgt_z * fwd_y;
    let up_y = rgt_z * fwd_x - rgt_x * fwd_z;
    let up_z = rgt_x * fwd_y - rgt_y * fwd_x;

    let l1x = 4.8_f64;
    let l1y = 6.4_f64;
    let l1z = 4.2_f64;
    let l2x = -5.2_f64;
    let l2y = 4.2_f64;
    let l2z = -1.8_f64;

    let inv_w = 1.0_f64 / 512.0;
    let inv_h = 1.0_f64 / 288.0;
    let aspect = 512.0_f64 * inv_h;
    let pi = 3.14159265358979323846_f64;
    let f0_glass = 0.042580332409972295_f64;

    for idx in 0..147456usize {
        let py_i = idx / 512usize;
        let px_i = idx - py_i * 512usize;

        let u = (((px_i as f64) + 0.5) * inv_w * 2.0 - 1.0) * aspect * 0.46;
        let v = (1.0 - ((py_i as f64) + 0.5) * inv_h * 2.0) * 0.46;

        let rdx_r = fwd_x + rgt_x * u + up_x * v;
        let rdy_r = fwd_y + rgt_y * u + up_y * v;
        let rdz_r = fwd_z + rgt_z * u + up_z * v;
        let inv_rd = 1.0 / (rdx_r * rdx_r + rdy_r * rdy_r + rdz_r * rdz_r).sqrt();

        let mut ox = cam_x;
        let mut oy = cam_y;
        let mut oz = cam_z;
        let mut dx = rdx_r * inv_rd;
        let mut dy = rdy_r * inv_rd;
        let mut dz = rdz_r * inv_rd;

        let mut acc_r = 0.0_f64;
        let mut acc_g = 0.0_f64;
        let mut acc_b = 0.0_f64;
        let mut tr_r = 1.0_f64;
        let mut tr_g = 1.0_f64;
        let mut tr_b = 1.0_f64;

        for _bounce in 0..5usize {
            let mut t_best = 100.0_f64;
            let mut hit_mat: i64 = -1;

            let ts0 = hit_sphere(ox, oy, oz, dx, dy, dz, 0.05, 0.38, -0.55, 1.38, t_best);
            if ts0 > 0.0 { t_best = ts0; hit_mat = 1; }
            let ts1 = hit_sphere(ox, oy, oz, dx, dy, dz, -2.05, 0.05, 0.95, 1.05, t_best);
            if ts1 > 0.0 { t_best = ts1; hit_mat = 2; }
            let ts2 = hit_sphere(ox, oy, oz, dx, dy, dz, 2.10, -0.02, 0.55, 0.98, t_best);
            if ts2 > 0.0 { t_best = ts2; hit_mat = 3; }
            let ts3 = hit_sphere(ox, oy, oz, dx, dy, dz, -0.85, 2.25, -2.65, 0.58, t_best);
            if ts3 > 0.0 { t_best = ts3; hit_mat = 4; }

            if abs_f64(dy) > 0.0001 {
                let tf = (floor_y - oy) / dy;
                if tf > 0.001 && tf < t_best {
                    t_best = tf;
                    hit_mat = 0;
                }
            }

            if hit_mat < 0 {
                acc_r += tr_r * eval_sky_r(dx, dy, dz);
                acc_g += tr_g * eval_sky_g(dx, dy, dz);
                acc_b += tr_b * eval_sky_b(dx, dy, dz);
                break;
            }

            let hx = ox + dx * t_best;
            let hy = oy + dy * t_best;
            let hz = oz + dz * t_best;

            let (nx, ny, nz) = match hit_mat {
                1 => {
                    let inv_n = 1.0 / 1.38;
                    ((hx - 0.05) * inv_n, (hy - 0.38) * inv_n, (hz + 0.55) * inv_n)
                }
                2 => {
                    let inv_n = 1.0 / 1.05;
                    ((hx + 2.05) * inv_n, (hy - 0.05) * inv_n, (hz - 0.95) * inv_n)
                }
                3 => {
                    let inv_n = 1.0 / 0.98;
                    ((hx - 2.10) * inv_n, (hy + 0.02) * inv_n, (hz - 0.55) * inv_n)
                }
                4 => {
                    let inv_n = 1.0 / 0.58;
                    ((hx + 0.85) * inv_n, (hy - 2.25) * inv_n, (hz + 2.65) * inv_n)
                }
                _ => (0.0, 1.0, 0.0),
            };

            let vx = -dx;
            let vy = -dy;
            let vz = -dz;

            if hit_mat == 4 {
                let ndv_e = clamp_f64(nx * vx + ny * vy + nz * vz, 0.0, 1.0);
                let rim = 1.0 - ndv_e;
                acc_r += tr_r * lerp_f64(1.40, 3.80, rim);
                acc_g += tr_g * lerp_f64(3.40, 2.10, rim);
                acc_b += tr_b * lerp_f64(4.20, 0.55, rim);
                break;
            }

            if hit_mat == 2 {
                let rdn_g = dx * nx + dy * ny + dz * nz;
                let entering = rdn_g < 0.0;
                let (nex, ney, nez) = if entering { (nx, ny, nz) } else { (-nx, -ny, -nz) };
                let eta = if entering { 1.0 / 1.52 } else { 1.52 };

                let cos_i = clamp_f64(-(dx * nex + dy * ney + dz * nez), 0.0, 1.0);
                let omc = 1.0 - cos_i;
                let omc2 = omc * omc;
                let fres = f0_glass + (1.0 - f0_glass) * (omc2 * omc2 * omc);

                let rdn_eff = dx * nex + dy * ney + dz * nez;
                let rfx = dx - 2.0 * rdn_eff * nex;
                let rfy = dy - 2.0 * rdn_eff * ney;
                let rfz = dz - 2.0 * rdn_eff * nez;

                let sr = eval_sky_r(rfx, rfy, rfz);
                let sg = eval_sky_g(rfx, rfy, rfz);
                let sb = eval_sky_b(rfx, rfy, rfz);

                let l1dx_g = l1x - hx;
                let l1dy_g = l1y - hy;
                let l1dz_g = l1z - hz;
                let inv_l1g = 1.0 / (l1dx_g * l1dx_g + l1dy_g * l1dy_g + l1dz_g * l1dz_g).sqrt();
                let rdl1 = clamp_f64((rfx * l1dx_g + rfy * l1dy_g + rfz * l1dz_g) * inv_l1g, 0.0, 1.0);
                let sg2 = rdl1 * rdl1;
                let sg4 = sg2 * sg2;
                let sg8 = sg4 * sg4;
                let sg16 = sg8 * sg8;
                let sg32 = sg16 * sg16;
                let spec_g = sg32 * 2.8;

                acc_r += tr_r * (fres * sr + spec_g * 1.1);
                acc_g += tr_g * (fres * sg + spec_g * 1.05);
                acc_b += tr_b * (fres * sb + spec_g * 1.0);

                let k_tir = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
                if k_tir < 0.0 {
                    ox = hx + nex * 0.002; oy = hy + ney * 0.002; oz = hz + nez * 0.002;
                    dx = rfx; dy = rfy; dz = rfz;
                } else {
                    let sq_k = k_tir.sqrt();
                    let coeff = eta * cos_i - sq_k;
                    let tx_r = eta * dx + coeff * nex;
                    let ty_r = eta * dy + coeff * ney;
                    let tz_r = eta * dz + coeff * nez;
                    let inv_t = 1.0 / (tx_r * tx_r + ty_r * ty_r + tz_r * tz_r).sqrt();
                    ox = hx - nex * 0.002; oy = hy - ney * 0.002; oz = hz - nez * 0.002;
                    dx = tx_r * inv_t; dy = ty_r * inv_t; dz = tz_r * inv_t;
                }
                let att = 1.0 - fres * 0.45;
                tr_r *= att * 0.93;
                tr_g *= att * 0.97;
                tr_b *= att * 1.00;
            } else {
                let (ar, ag, ab, rough, metallic, refl_k) = if hit_mat == 0 {
                    if checker_dark(hx, hz) == 1 {
                        (0.06, 0.08, 0.12, 0.22, 0.0, 0.32)
                    } else {
                        (0.62, 0.61, 0.58, 0.36, 0.0, 0.18)
                    }
                } else if hit_mat == 1 {
                    (0.95, 0.76, 0.36, 0.08, 0.95, 0.84)
                } else {
                    (0.92, 0.24, 0.26, 0.44, 0.05, 0.14)
                };

                let ndv_r = nx * vx + ny * vy + nz * vz;
                let ndv = if ndv_r > 0.001 { ndv_r } else { 0.001 };

                let l1dx_r = l1x - hx;
                let l1dy_r = l1y - hy;
                let l1dz_r = l1z - hz;
                let d1_sq = l1dx_r * l1dx_r + l1dy_r * l1dy_r + l1dz_r * l1dz_r;
                let d1 = d1_sq.sqrt();
                let inv_d1 = 1.0 / d1;
                let l1dx = l1dx_r * inv_d1;
                let l1dy = l1dy_r * inv_d1;
                let l1dz = l1dz_r * inv_d1;

                let sh1 = in_shadow(hx + nx * 0.003, hy + ny * 0.003, hz + nz * 0.003, l1dx, l1dy, l1dz, d1);
                let ndl1_r = nx * l1dx + ny * l1dy + nz * l1dz;
                let ndl1 = if ndl1_r > 0.0 { ndl1_r } else { 0.0 };

                let h1x_r = vx + l1dx;
                let h1y_r = vy + l1dy;
                let h1z_r = vz + l1dz;
                let inv_h1 = 1.0 / (h1x_r * h1x_r + h1y_r * h1y_r + h1z_r * h1z_r + 0.000000000001).sqrt();
                let ndh1_r = (nx * h1x_r + ny * h1y_r + nz * h1z_r) * inv_h1;
                let ndh1 = if ndh1_r > 0.0 { ndh1_r } else { 0.0 };

                let a_r = rough * rough;
                let a2 = a_r * a_r;
                let den1 = ndh1 * ndh1 * (a2 - 1.0) + 1.0;
                let ndf1 = a2 / (pi * den1 * den1 + 0.000000000001);
                let kg = (rough + 1.0) * (rough + 1.0) * 0.125;
                let g1 = (ndv / (ndv * (1.0 - kg) + kg)) * (ndl1 / (ndl1 * (1.0 - kg) + kg));
                let spec1 = (ndf1 * g1) / (4.0 * ndv * ndl1 + 0.001);
                let att1 = 38.0 / (1.0 + d1_sq * 0.18);

                let l2dx_r = l2x - hx;
                let l2dy_r = l2y - hy;
                let l2dz_r = l2z - hz;
                let d2_sq = l2dx_r * l2dx_r + l2dy_r * l2dy_r + l2dz_r * l2dz_r;
                let d2 = d2_sq.sqrt();
                let inv_d2 = 1.0 / d2;
                let l2dx = l2dx_r * inv_d2;
                let l2dy = l2dy_r * inv_d2;
                let l2dz = l2dz_r * inv_d2;

                let sh2 = in_shadow(hx + nx * 0.003, hy + ny * 0.003, hz + nz * 0.003, l2dx, l2dy, l2dz, d2);
                let ndl2_r = nx * l2dx + ny * l2dy + nz * l2dz;
                let ndl2 = if ndl2_r > 0.0 { ndl2_r } else { 0.0 };

                let h2x_r = vx + l2dx;
                let h2y_r = vy + l2dy;
                let h2z_r = vz + l2dz;
                let inv_h2 = 1.0 / (h2x_r * h2x_r + h2y_r * h2y_r + h2z_r * h2z_r + 0.000000000001).sqrt();
                let ndh2_r = (nx * h2x_r + ny * h2y_r + nz * h2z_r) * inv_h2;
                let ndh2 = if ndh2_r > 0.0 { ndh2_r } else { 0.0 };

                let den2 = ndh2 * ndh2 * (a2 - 1.0) + 1.0;
                let ndf2 = a2 / (pi * den2 * den2 + 0.000000000001);
                let g2 = (ndv / (ndv * (1.0 - kg) + kg)) * (ndl2 / (ndl2 * (1.0 - kg) + kg));
                let spec2 = (ndf2 * g2) / (4.0 * ndv * ndl2 + 0.001);
                let att2 = 22.0 / (1.0 + d2_sq * 0.22);

                let f0r = lerp_f64(0.04, ar, metallic);
                let f0g = lerp_f64(0.04, ag, metallic);
                let f0b = lerp_f64(0.04, ab, metallic);
                let omv = 1.0 - ndv;
                let omv2 = omv * omv;
                let fk = omv2 * omv2 * omv;
                let fr = f0r + (1.0 - f0r) * fk;
                let fg = f0g + (1.0 - f0g) * fk;
                let fb = f0b + (1.0 - f0b) * fk;

                let kdr = (1.0 - fr) * (1.0 - metallic) / pi;
                let kdg = (1.0 - fg) * (1.0 - metallic) / pi;
                let kdb = (1.0 - fb) * (1.0 - metallic) / pi;

                let mut lr = (kdr * ar + fr * spec1) * 1.15 * att1 * ndl1 * sh1;
                let mut lg = (kdg * ag + fg * spec1) * 0.96 * att1 * ndl1 * sh1;
                let mut lb = (kdb * ab + fb * spec1) * 0.74 * att1 * ndl1 * sh1;

                lr += (kdr * ar + fr * spec2) * 0.42 * att2 * ndl2 * sh2;
                lg += (kdg * ag + fg * spec2) * 0.72 * att2 * ndl2 * sh2;
                lb += (kdb * ab + fb * spec2) * 1.12 * att2 * ndl2 * sh2;

                let ex_d = -0.85 - hx;
                let ey_d = 2.25 - hy;
                let ez_d = -2.65 - hz;
                let de_sq = ex_d * ex_d + ey_d * ey_d + ez_d * ez_d;
                let inv_de = 1.0 / (de_sq + 0.001).sqrt();
                let ndle_r = (nx * ex_d + ny * ey_d + nz * ez_d) * inv_de;
                let ndle = if ndle_r > 0.0 { ndle_r } else { 0.0 };
                let att_e = ndle / (0.35 + de_sq * 0.55);
                lr += ar * att_e * 0.55;
                lg += ag * att_e * 1.10;
                lb += ab * att_e * 1.45;

                let hemi = ny * 0.5 + 0.5;
                lr += ar * lerp_f64(0.06, 0.14, hemi);
                lg += ag * lerp_f64(0.07, 0.16, hemi);
                lb += ab * lerp_f64(0.10, 0.22, hemi);

                if hit_mat == 0 {
                    let fog = 1.0 / (1.0 + t_best * t_best * 0.0045);
                    lr = lerp_f64(eval_sky_r(dx, dy, dz), lr, fog);
                    lg = lerp_f64(eval_sky_g(dx, dy, dz), lg, fog);
                    lb = lerp_f64(eval_sky_b(dx, dy, dz), lb, fog);
                }

                acc_r += tr_r * lr;
                acc_g += tr_g * lg;
                acc_b += tr_b * lb;

                tr_r *= refl_k * lerp_f64(1.0, ar, metallic);
                tr_g *= refl_k * lerp_f64(1.0, ag, metallic);
                tr_b *= refl_k * lerp_f64(1.0, ab, metallic);

                if tr_r < 0.01 && tr_g < 0.01 && tr_b < 0.01 {
                    break;
                }

                let rdn = dx * nx + dy * ny + dz * nz;
                ox = hx + nx * 0.002; oy = hy + ny * 0.002; oz = hz + nz * 0.002;
                dx = dx - 2.0 * rdn * nx;
                dy = dy - 2.0 * rdn * ny;
                dz = dz - 2.0 * rdn * nz;
            }
        }

        fb_r[idx] = clamp_f64(aces_gamma(acc_r) * 255.0 + 0.5, 0.0, 255.0) as u8;
        fb_g[idx] = clamp_f64(aces_gamma(acc_g) * 255.0 + 0.5, 0.0, 255.0) as u8;
        fb_b[idx] = clamp_f64(aces_gamma(acc_b) * 255.0 + 0.5, 0.0, 255.0) as u8;
    }
}

fn main() {
    let mut fb_r = vec![0u8; 147456];
    let mut fb_g = vec![0u8; 147456];
    let mut fb_b = vec![0u8; 147456];
    render_whitted_raytrace(&mut fb_r, &mut fb_g, &mut fb_b);

    let mut checksum: i64 = 0;
    for idx in 0..147456usize {
        let py_i = idx / 512usize;
        let px_i = idx - py_i * 512usize;
        let w = (((py_i * 31 + px_i * 17) & 255) as i64) + 1;
        checksum += ((fb_r[idx] as i64) * 3 + (fb_g[idx] as i64) * 5 + (fb_b[idx] as i64) * 7) * w;
    }
    println!("checksum={}", checksum);
}
