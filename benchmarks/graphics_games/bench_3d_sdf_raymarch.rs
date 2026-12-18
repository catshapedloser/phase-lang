const W: usize = 640;
const H: usize = 360;
const N_PIX: usize = W * H;

#[inline(always)]
fn clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline(always)]
fn smin(a: f64, b: f64, k: f64) -> f64 {
    let diff = a - b;
    let abs_d = if diff < 0.0 { -diff } else { diff };
    let h_raw = k - abs_d;
    let h = if h_raw > 0.0 { h_raw / k } else { 0.0 };
    let m = if a < b { a } else { b };
    m - h * h * k * 0.25
}

#[inline(always)]
fn sdf_metal(px: f64, py: f64, pz: f64) -> f64 {
    let qx = px;
    let qy = py - 1.32;
    let qz = pz;
    let ty = 0.8 * qy - 0.6 * qz;
    let tz = 0.6 * qy + 0.8 * qz;
    let tx = 0.96 * qx - 0.28 * ty;
    let ty2 = 0.28 * qx + 0.96 * ty;
    let q_xz = (tx * tx + tz * tz).sqrt() - 0.86;
    let d_torus = (q_xz * q_xz + ty2 * ty2).sqrt() - 0.25;
    let d_core = (qx * qx + qy * qy + qz * qz).sqrt() - 0.50;
    smin(d_torus, d_core, 0.45)
}

#[inline(always)]
fn sdf_c1(px: f64, py: f64, pz: f64) -> f64 {
    let dx = px + 1.38;
    let dy = py - 0.72;
    let dz = pz - 0.65;
    (dx * dx + dy * dy + dz * dz).sqrt() - 0.34
}

#[inline(always)]
fn sdf_c2(px: f64, py: f64, pz: f64) -> f64 {
    let dx = px - 1.42;
    let dy = py - 0.68;
    let dz = pz - 0.55;
    (dx * dx + dy * dy + dz * dz).sqrt() - 0.32
}

#[inline(always)]
fn sdf_scene(px: f64, py: f64, pz: f64) -> f64 {
    let mut d = py;
    let by = py - 1.32;
    let bs = px * px + by * by + pz * pz;
    if bs > 5.76 {
        let db = bs.sqrt() - 2.05;
        return if db < d { db } else { d };
    }
    let dm = sdf_metal(px, py, pz);
    if dm < d {
        d = dm;
    }
    let d1 = sdf_c1(px, py, pz);
    if d1 < d {
        d = d1;
    }
    let d2 = sdf_c2(px, py, pz);
    if d2 < d {
        d = d2;
    }
    d
}

#[inline(always)]
fn scene_mat(px: f64, py: f64, pz: f64) -> i64 {
    let mut d = py;
    let mut mat: i64 = 0;
    let dm = sdf_metal(px, py, pz);
    if dm < d {
        d = dm;
        mat = 1;
    }
    let d1 = sdf_c1(px, py, pz);
    if d1 < d {
        d = d1;
        mat = 2;
    }
    let d2 = sdf_c2(px, py, pz);
    if d2 < d {
        mat = 3;
    }
    mat
}

#[inline(always)]
fn aces_gamma(x: f64) -> f64 {
    let cx = if x > 0.0 { x } else { 0.0 };
    let num = cx * (2.51 * cx + 0.03);
    let den = cx * (2.43 * cx + 0.59) + 0.14;
    clamp_f64(num / den, 0.0, 1.0).sqrt()
}

#[inline(always)]
fn checker_dark(px: f64, pz: f64) -> i64 {
    let s = (px * 1.25).floor() + (pz * 1.25).floor();
    let half_s = (s * 0.5).floor();
    let rem = s - 2.0 * half_s;
    if rem < 0.5 { 1 } else { 0 }
}

#[inline(always)]
fn soft_shadow(ox: f64, oy: f64, oz: f64, lx: f64, ly: f64, lz: f64) -> f64 {
    let mut sh = 1.0;
    let mut st = 0.08;
    for _ in 0..6 {
        let sd = sdf_scene(ox + lx * st, oy + ly * st, oz + lz * st);
        if sd < 0.003 {
            return 0.0;
        }
        let cand = 8.0 * sd / st;
        if cand < sh {
            sh = cand;
        }
        st += clamp_f64(sd, 0.10, 0.85);
        if st > 6.5 {
            break;
        }
    }
    clamp_f64(sh, 0.0, 1.0)
}

#[inline(always)]
fn calc_ao(px: f64, py: f64, pz: f64, nx: f64, ny: f64, nz: f64) -> f64 {
    let dd1 = sdf_scene(px + nx * 0.06, py + ny * 0.06, pz + nz * 0.06);
    let dd2 = sdf_scene(px + nx * 0.22, py + ny * 0.22, pz + nz * 0.22);
    let ao = (0.06 - dd1) + (0.22 - dd2) * 0.65;
    clamp_f64(1.0 - 2.4 * ao, 0.08, 1.0)
}

fn render_sdf(fb_r: &mut [u8], fb_g: &mut [u8], fb_b: &mut [u8]) {
    let rox = 0.0;
    let roy: f64 = 1.85;
    let roz: f64 = 4.6;

    let fy = 1.12 - roy;
    let fz = 0.0 - roz;
    let inv_f = 1.0 / (fy * fy + fz * fz).sqrt();
    let wwy = fy * inv_f;
    let wwz = fz * inv_f;
    let vy = -wwz;
    let vz = wwy;
    let fl = 1.85;

    let inv_l = 1.0 / (0.58_f64 * 0.58 + 0.72 * 0.72 + 0.38 * 0.38).sqrt();
    let lx = 0.58 * inv_l;
    let ly = 0.72 * inv_l;
    let lz = 0.38 * inv_l;

    for y in 0..H {
        let v = (360.0 - 2.0 * (y as f64 + 0.5)) / 360.0;
        for x in 0..W {
            let u = (2.0 * (x as f64 + 0.5) - 640.0) / 360.0;
            let rx = u;
            let ry = v * vy + fl * wwy;
            let rz = v * vz + fl * wwz;
            let inv_r = 1.0 / (rx * rx + ry * ry + rz * rz).sqrt();
            let rdx = rx * inv_r;
            let rdy = ry * inv_r;
            let rdz = rz * inv_r;

            let mut t = 0.0;
            let mut hit: i64 = 0;

            for _ in 0..20 {
                let px = rox + rdx * t;
                let py = roy + rdy * t;
                let pz = roz + rdz * t;
                let d = sdf_scene(px, py, pz);
                if d < 0.004 {
                    hit = 1;
                    break;
                }
                t += d;
                if t > 14.0 {
                    break;
                }
            }

            if hit == 0 && rdy < -0.002 {
                let t_fl = -roy / rdy;
                if t_fl > 0.0 && t_fl < 38.0 {
                    t = t_fl;
                    hit = 1;
                }
            }

            let t_sky = clamp_f64(rdy * 0.85 + 0.15, 0.0, 1.0);
            let ay = if rdy < 0.0 { -rdy } else { rdy };
            let hz = 1.0 - clamp_f64(ay * 4.5, 0.0, 1.0);
            let hz2 = hz * hz;
            let sd_raw = rdx * lx + rdy * ly + rdz * lz;
            let sd = if sd_raw > 0.0 { sd_raw } else { 0.0 };
            let s2 = sd * sd;
            let s4 = s2 * s2;
            let s8 = s4 * s4;
            let s16 = s8 * s8;
            let s32 = s16 * s16;
            let s64 = s32 * s32;
            let sun_k = s8 * 0.18 + s64 * 1.8;

            let skr = 0.11 * (1.0 - t_sky) + 0.015 * t_sky + 0.34 * hz2 + 1.35 * sun_k;
            let skg = 0.08 * (1.0 - t_sky) + 0.030 * t_sky + 0.15 * hz2 + 0.88 * sun_k;
            let skb = 0.20 * (1.0 - t_sky) + 0.110 * t_sky + 0.22 * hz2 + 0.52 * sun_k;

            let mut cr = skr;
            let mut cg = skg;
            let mut cb = skb;

            let t_max = if hit == 1 { t } else { 14.0 };
            let tc1 = clamp_f64((-1.38 - rox) * rdx + (0.72 - roy) * rdy + (0.65 - roz) * rdz, 0.0, t_max);
            let vc1x = rox + rdx * tc1 + 1.38;
            let vc1y = roy + rdy * tc1 - 0.72;
            let vc1z = roz + rdz * tc1 - 0.65;
            let g1 = 0.085 / (0.07 + (vc1x * vc1x + vc1y * vc1y + vc1z * vc1z) * 5.2);

            let tc2 = clamp_f64((1.42 - rox) * rdx + (0.68 - roy) * rdy + (0.55 - roz) * rdz, 0.0, t_max);
            let vc2x = rox + rdx * tc2 - 1.42;
            let vc2y = roy + rdy * tc2 - 0.68;
            let vc2z = roz + rdz * tc2 - 0.55;
            let g2 = 0.085 / (0.07 + (vc2x * vc2x + vc2y * vc2y + vc2z * vc2z) * 5.2);

            let glow_r = g2 * 1.65 + g1 * 0.08;
            let glow_g = g1 * 1.18 + g2 * 0.22;
            let glow_b = g1 * 1.68 + g2 * 0.62;

            if hit == 1 {
                let px = rox + rdx * t;
                let py = roy + rdy * t;
                let pz = roz + rdz * t;

                let mat = if py < 0.006 { 0 } else { scene_mat(px, py, pz) };
                let mut nx = 0.0;
                let mut ny = 1.0;
                let mut nz = 0.0;
                if mat != 0 {
                    let eps = 0.0012;
                    let e1 = sdf_scene(px + eps, py - eps, pz - eps);
                    let e2 = sdf_scene(px - eps, py - eps, pz + eps);
                    let e3 = sdf_scene(px - eps, py + eps, pz - eps);
                    let e4 = sdf_scene(px + eps, py + eps, pz + eps);
                    let nx_raw = e1 - e2 - e3 + e4;
                    let ny_raw = -e1 - e2 + e3 + e4;
                    let nz_raw = -e1 + e2 - e3 + e4;
                    let inv_n = 1.0 / (nx_raw * nx_raw + ny_raw * ny_raw + nz_raw * nz_raw).sqrt();
                    nx = nx_raw * inv_n;
                    ny = ny_raw * inv_n;
                    nz = nz_raw * inv_n;
                }

                let mut ar = 0.44;
                let mut ag = 0.43;
                let mut ab = 0.47;
                let mut er = 0.0;
                let mut eg = 0.0;
                let mut eb = 0.0;
                let mut refl_k = 0.48;
                let mut spec_k = 0.55;

                if mat == 0 {
                    if checker_dark(px, pz) == 1 {
                        ar = 0.035;
                        ag = 0.042;
                        ab = 0.068;
                    }
                } else if mat == 1 {
                    ar = 0.88;
                    ag = 0.58;
                    ab = 0.30;
                    refl_k = 0.68;
                    spec_k = 1.65;
                } else if mat == 2 {
                    ar = 0.12;
                    ag = 0.88;
                    ab = 1.00;
                    er = 0.18;
                    eg = 1.25;
                    eb = 1.65;
                    refl_k = 0.38;
                    spec_k = 1.30;
                } else {
                    ar = 1.00;
                    ag = 0.22;
                    ab = 0.54;
                    er = 1.60;
                    eg = 0.26;
                    eb = 0.68;
                    refl_k = 0.38;
                    spec_k = 1.30;
                }

                let r2_xz = px * px + pz * pz;
                let mut sh = 1.0;
                let mut occ = 1.0;
                if mat != 0 || r2_xz < 16.0 {
                    sh = soft_shadow(px + nx * 0.01, py + ny * 0.01, pz + nz * 0.01, lx, ly, lz);
                    occ = calc_ao(px, py, pz, nx, ny, nz);
                }

                let ndotl_raw = nx * lx + ny * ly + nz * lz;
                let ndotl = if ndotl_raw > 0.0 { ndotl_raw } else { 0.0 };

                let hx = lx - rdx;
                let hy = ly - rdy;
                let hz_v = lz - rdz;
                let inv_h = 1.0 / (hx * hx + hy * hy + hz_v * hz_v).sqrt();
                let nh_raw = (nx * hx + ny * hy + nz * hz_v) * inv_h;
                let nh = if nh_raw > 0.0 { nh_raw } else { 0.0 };
                let sp2 = nh * nh;
                let sp4 = sp2 * sp2;
                let sp8 = sp4 * sp4;
                let sp16 = sp8 * sp8;
                let sp32 = sp16 * sp16;

                let ndotv = clamp_f64(-(nx * rdx + ny * rdy + nz * rdz), 0.0, 1.0);
                let f1 = 1.0 - ndotv;
                let f2 = f1 * f1;
                let fresnel = f2 * f2 * f1;

                let sun_d = ndotl * sh;
                let sky_amb = (0.5 + 0.5 * ny) * occ;

                let mut lr = ar * (sun_d * 1.35 + sky_amb * 0.14) + sp32 * sh * spec_k * 1.4 + er;
                let mut lg = ag * (sun_d * 1.22 + sky_amb * 0.16) + sp32 * sh * spec_k * 1.15 + eg;
                let mut lb = ab * (sun_d * 1.05 + sky_amb * 0.28) + sp32 * sh * spec_k * 0.90 + eb;

                let p1x = -1.38 - px;
                let p1y = 0.72 - py;
                let p1z = 0.65 - pz;
                let d1_sq = p1x * p1x + p1y * p1y + p1z * p1z;
                let inv_p1 = 1.0 / (d1_sq + 0.0001).sqrt();
                let nl1_raw = (nx * p1x + ny * p1y + nz * p1z) * inv_p1;
                let nl1 = if nl1_raw > 0.0 { nl1_raw } else { 0.0 };
                let att1 = nl1 / (0.28 + d1_sq * 0.72);

                let p2x = 1.42 - px;
                let p2y = 0.68 - py;
                let p2z = 0.55 - pz;
                let d2_sq = p2x * p2x + p2y * p2y + p2z * p2z;
                let inv_p2 = 1.0 / (d2_sq + 0.0001).sqrt();
                let nl2_raw = (nx * p2x + ny * p2y + nz * p2z) * inv_p2;
                let nl2 = if nl2_raw > 0.0 { nl2_raw } else { 0.0 };
                let att2 = nl2 / (0.28 + d2_sq * 0.72);

                lr += ar * (att1 * 0.22 + att2 * 1.85) + 0.55 * fresnel * occ;
                lg += ag * (att1 * 1.45 + att2 * 0.30) + 0.72 * fresnel * occ;
                lb += ab * (att1 * 1.90 + att2 * 0.75) + 1.15 * fresnel * occ;

                let rdotn = rdx * nx + rdy * ny + rdz * nz;
                let refx = rdx - 2.0 * rdotn * nx;
                let refy = rdy - 2.0 * rdotn * ny;
                let refz = rdz - 2.0 * rdotn * nz;

                let rt_sky = clamp_f64(refy * 0.85 + 0.15, 0.0, 1.0);
                let ray_abs = if refy < 0.0 { -refy } else { refy };
                let rhz = 1.0 - clamp_f64(ray_abs * 4.5, 0.0, 1.0);
                let rhz2 = rhz * rhz;
                let rsd_raw = refx * lx + refy * ly + refz * lz;
                let rsd = if rsd_raw > 0.0 { rsd_raw } else { 0.0 };
                let rs2 = rsd * rsd;
                let rs4 = rs2 * rs2;
                let rs8 = rs4 * rs4;
                let rs16 = rs8 * rs8;
                let rs32 = rs16 * rs16;
                let rs64 = rs32 * rs32;
                let rsun = rs8 * 0.18 + rs64 * 1.8;

                let mut rr = 0.11 * (1.0 - rt_sky) + 0.015 * rt_sky + 0.34 * rhz2 + 1.35 * rsun;
                let mut rg = 0.08 * (1.0 - rt_sky) + 0.030 * rt_sky + 0.15 * rhz2 + 0.88 * rsun;
                let mut rb = 0.20 * (1.0 - rt_sky) + 0.110 * rt_sky + 0.22 * rhz2 + 0.52 * rsun;

                if refy < -0.002 {
                    let tr_fl = -py / refy;
                    if tr_fl > 0.0 && tr_fl < 24.0 {
                        let rfx = px + refx * tr_fl;
                        let rfz = pz + refz * tr_fl;
                        if checker_dark(rfx, rfz) == 1 {
                            rr = 0.04;
                            rg = 0.05;
                            rb = 0.08;
                        } else {
                            rr = 0.38;
                            rg = 0.37;
                            rb = 0.40;
                        }
                    }
                } else {
                    let rtc_m = clamp_f64((0.0 - px) * refx + (1.32 - py) * refy + (0.0 - pz) * refz, 0.0, 10.0);
                    let rmx = px + refx * rtc_m;
                    let rmy = py + refy * rtc_m - 1.32;
                    let rmz = pz + refz * rtc_m;
                    let rm_d2 = rmx * rmx + rmy * rmy + rmz * rmz;
                    if rm_d2 < 1.35 {
                        let w_m = 1.0 - rm_d2 / 1.35;
                        rr = rr * (1.0 - w_m) + 0.92 * w_m;
                        rg = rg * (1.0 - w_m) + 0.62 * w_m;
                        rb = rb * (1.0 - w_m) + 0.34 * w_m;
                    }
                    let rtc1 = clamp_f64((-1.38 - px) * refx + (0.72 - py) * refy + (0.65 - pz) * refz, 0.0, 10.0);
                    let rc1x = px + refx * rtc1 + 1.38;
                    let rc1y = py + refy * rtc1 - 0.72;
                    let rc1z = pz + refz * rtc1 - 0.65;
                    let rg1 = 0.24 / (0.08 + (rc1x * rc1x + rc1y * rc1y + rc1z * rc1z) * 4.2);

                    let rtc2 = clamp_f64((1.42 - px) * refx + (0.68 - py) * refy + (0.55 - pz) * refz, 0.0, 10.0);
                    let rc2x = px + refx * rtc2 - 1.42;
                    let rc2y = py + refy * rtc2 - 0.68;
                    let rc2z = pz + refz * rtc2 - 0.55;
                    let rg2 = 0.24 / (0.08 + (rc2x * rc2x + rc2y * rc2y + rc2z * rc2z) * 4.2);

                    rr += rg2 * 1.55 + rg1 * 0.12;
                    rg += rg1 * 1.25 + rg2 * 0.22;
                    rb += rg1 * 1.65 + rg2 * 0.62;
                }

                let rmix = refl_k * (0.35 + 0.65 * fresnel);
                lr = lr * (1.0 - rmix) + rr * rmix;
                lg = lg * (1.0 - rmix) + rg * rmix;
                lb = lb * (1.0 - rmix) + rb * rmix;

                let fog = 1.0 / (1.0 + t * t * 0.0055);
                cr = lr * fog + skr * (1.0 - fog);
                cg = lg * fog + skg * (1.0 - fog);
                cb = lb * fog + skb * (1.0 - fog);
            }

            let idx = y * W + x;
            fb_r[idx] = (aces_gamma(cr + glow_r) * 255.0) as u8;
            fb_g[idx] = (aces_gamma(cg + glow_g) * 255.0) as u8;
            fb_b[idx] = (aces_gamma(cb + glow_b) * 255.0) as u8;
        }
    }
}

fn main() {
    let mut fb_r = vec![0u8; N_PIX];
    let mut fb_g = vec![0u8; N_PIX];
    let mut fb_b = vec![0u8; N_PIX];
    render_sdf(&mut fb_r, &mut fb_g, &mut fb_b);
    let mut checksum: i64 = 0;
    for i in 0..N_PIX {
        let w = (i % 7) as i64 + 1;
        checksum += (fb_r[i] as i64 * 3 + fb_g[i] as i64 * 5 + fb_b[i] as i64 * 7) * w;
    }
    println!("{}", checksum);
}
