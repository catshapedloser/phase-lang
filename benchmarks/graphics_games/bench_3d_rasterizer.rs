const W: usize = 640;
const H: usize = 360;
const N_PIX: usize = W * H;
const N_TRIS: usize = 3728;
const PI: f64 = 3.14159265358979323846;
const TWO_PI: f64 = 6.28318530717958647692;

#[inline(always)]
fn clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo { lo } else if x > hi { hi } else { x }
}

#[inline(always)]
fn aces_gamma(x: f64) -> f64 {
    let cx = if x > 0.0 { x } else { 0.0 };
    let num = cx * (2.51 * cx + 0.03);
    let den = cx * (2.43 * cx + 0.59) + 0.14;
    clamp_f64(num / den, 0.0, 1.0).sqrt()
}

fn torus_pos(u: f64, v: f64) -> (f64, f64, f64) {
    let (cu, su) = (u.cos(), u.sin());
    let (cv, sv) = (v.cos(), v.sin());
    let rm = 0.26 * (1.0 + 0.13 * (6.0 * u).cos() * (3.0 * v).cos());
    let rad = 0.96 + rm * cv;
    let px = rad * cu;
    let py = rm * sv;
    let pz = rad * su;
    let (cx, sx) = (0.55_f64.cos(), 0.55_f64.sin());
    let y1 = py * cx - pz * sx;
    let z1 = py * sx + pz * cx;
    let (cy, sy) = ((-0.35_f64).cos(), (-0.35_f64).sin());
    (px * cy + z1 * sy, y1 + 1.42, -px * sy + z1 * cy)
}

fn main() {
    let mut v0x = vec![0.0_f64; N_TRIS];
    let mut v0y = vec![0.0_f64; N_TRIS];
    let mut v0z = vec![0.0_f64; N_TRIS];
    let mut v1x = vec![0.0_f64; N_TRIS];
    let mut v1y = vec![0.0_f64; N_TRIS];
    let mut v1z = vec![0.0_f64; N_TRIS];
    let mut v2x = vec![0.0_f64; N_TRIS];
    let mut v2y = vec![0.0_f64; N_TRIS];
    let mut v2z = vec![0.0_f64; N_TRIS];
    let mut mat_id = vec![0_i64; N_TRIS];

    let mut idx = 0_usize;
    let mut push = |a: (f64, f64, f64), b: (f64, f64, f64), c: (f64, f64, f64), m: i64| {
        v0x[idx] = a.0; v0y[idx] = a.1; v0z[idx] = a.2;
        v1x[idx] = b.0; v1y[idx] = b.1; v1z[idx] = b.2;
        v2x[idx] = c.0; v2y[idx] = c.1; v2z[idx] = c.2;
        mat_id[idx] = m;
        idx += 1;
    };

    for i in 0..48 {
        let u0 = TWO_PI * (i as f64 / 48.0);
        let u1 = TWO_PI * ((i + 1) as f64 / 48.0);
        for j in 0..24 {
            let v0 = TWO_PI * (j as f64 / 24.0);
            let v1 = TWO_PI * ((j + 1) as f64 / 24.0);
            let p00 = torus_pos(u0, v0);
            let p10 = torus_pos(u1, v0);
            let p11 = torus_pos(u1, v1);
            let p01 = torus_pos(u0, v1);
            push(p00, p01, p11, 2);
            push(p00, p11, p10, 2);
        }
    }

    let mut add_ellipsoid = |su: usize, sv: usize, ox: f64, oy: f64, oz: f64, rx: f64, ry: f64, rz: f64, m: i64| {
        for i in 0..su {
            let u0 = TWO_PI * (i as f64 / su as f64);
            let u1 = TWO_PI * ((i + 1) as f64 / su as f64);
            let (cu0, su0, cu1, su1) = (u0.cos(), u0.sin(), u1.cos(), u1.sin());
            for j in 0..sv {
                let v0 = PI * (j as f64 / sv as f64);
                let v1 = PI * ((j + 1) as f64 / sv as f64);
                let (sv0, cv0, sv1, cv1) = (v0.sin(), v0.cos(), v1.sin(), v1.cos());
                let p00 = (ox + rx * sv0 * cu0, oy + ry * cv0, oz + rz * sv0 * su0);
                let p10 = (ox + rx * sv0 * cu1, oy + ry * cv0, oz + rz * sv0 * su1);
                let p11 = (ox + rx * sv1 * cu1, oy + ry * cv1, oz + rz * sv1 * su1);
                let p01 = (ox + rx * sv1 * cu0, oy + ry * cv1, oz + rz * sv1 * su0);
                push(p00, p10, p11, m);
                push(p00, p11, p01, m);
            }
        }
    };

    add_ellipsoid(20, 10, 0.0, 1.42, 0.0, 0.43, 0.43, 0.43, 3);
    add_ellipsoid(16, 8, -1.78, 0.92, 0.72, 0.28, 0.39, 0.28, 3);
    add_ellipsoid(16, 8, 1.82, 0.86, 0.58, 0.26, 0.37, 0.26, 4);

    let span = 28.8_f64;
    let half = 14.4_f64;
    let step = span / 16.0;
    for i in 0..16 {
        let x0 = -half + i as f64 * step;
        let x1 = x0 + step;
        for j in 0..16 {
            let z0 = -half + j as f64 * step;
            let z1 = z0 + step;
            let m = if (i + j) % 2 == 0 { 0 } else { 1 };
            push((x0, 0.0, z0), (x0, 0.0, z1), (x1, 0.0, z1), m);
            push((x0, 0.0, z0), (x1, 0.0, z1), (x1, 0.0, z0), m);
        }
    }

    let mut s0x = vec![0.0_f64; N_TRIS];
    let mut s0y = vec![0.0_f64; N_TRIS];
    let mut iw0 = vec![0.0_f64; N_TRIS];
    let mut s1x = vec![0.0_f64; N_TRIS];
    let mut s1y = vec![0.0_f64; N_TRIS];
    let mut iw1 = vec![0.0_f64; N_TRIS];
    let mut s2x = vec![0.0_f64; N_TRIS];
    let mut s2y = vec![0.0_f64; N_TRIS];
    let mut iw2 = vec![0.0_f64; N_TRIS];
    let mut fnx = vec![0.0_f64; N_TRIS];
    let mut fny = vec![0.0_f64; N_TRIS];
    let mut fnz = vec![0.0_f64; N_TRIS];
    let mut inv_area = vec![0.0_f64; N_TRIS];
    let mut t_min_x = vec![0_i64; N_TRIS];
    let mut t_max_x = vec![0_i64; N_TRIS];
    let mut t_min_y = vec![0_i64; N_TRIS];
    let mut t_max_y = vec![0_i64; N_TRIS];
    let mut t_valid = vec![0_i64; N_TRIS];
    let mut p0xw = vec![0.0_f64; N_TRIS];
    let mut p0yw = vec![0.0_f64; N_TRIS];
    let mut p0zw = vec![0.0_f64; N_TRIS];
    let mut p1xw = vec![0.0_f64; N_TRIS];
    let mut p1yw = vec![0.0_f64; N_TRIS];
    let mut p1zw = vec![0.0_f64; N_TRIS];
    let mut p2xw = vec![0.0_f64; N_TRIS];
    let mut p2yw = vec![0.0_f64; N_TRIS];
    let mut p2zw = vec![0.0_f64; N_TRIS];

    let mut skr_buf = vec![0.0_f64; N_PIX];
    let mut skg_buf = vec![0.0_f64; N_PIX];
    let mut skb_buf = vec![0.0_f64; N_PIX];
    let mut zbuf = vec![1e9_f64; N_PIX];
    let mut fb_r = vec![0_u8; N_PIX];
    let mut fb_g = vec![0_u8; N_PIX];
    let mut fb_b = vec![0_u8; N_PIX];

    let (cam_x, cam_y, cam_z) = (0.0_f64, 2.55_f64, 5.85_f64);
    let (fx, fy, fz) = (-cam_x, 1.15 - cam_y, -cam_z);
    let inv_f = 1.0 / (fx * fx + fy * fy + fz * fz).sqrt();
    let (fwx, fwy, fwz) = (fx * inv_f, fy * inv_f, fz * inv_f);
    let inv_r = 1.0 / (fwz * fwz + fwx * fwx).sqrt();
    let (rx, ry, rz) = (-fwz * inv_r, 0.0_f64, fwx * inv_r);
    let (ux, uy, uz) = (ry * fwz - rz * fwy, rz * fwx - rx * fwz, rx * fwy - ry * fwx);

    let (width, height, focal) = (640.0_f64, 360.0_f64, 1.90_f64);
    let (proj_x, proj_y) = (focal / (width / height), focal);
    let inv_l = 1.0 / (0.56_f64 * 0.56 + 0.72 * 0.72 + 0.42 * 0.42).sqrt();
    let (lx, ly, lz) = (0.56 * inv_l, 0.72 * inv_l, 0.42 * inv_l);

    for t in 0..N_TRIS {
        let (x0, y0, z0) = (v0x[t], v0y[t], v0z[t]);
        let (x1, y1, z1) = (v1x[t], v1y[t], v1z[t]);
        let (x2, y2, z2) = (v2x[t], v2y[t], v2z[t]);

        let (dx0, dy0, dz0) = (x0 - cam_x, y0 - cam_y, z0 - cam_z);
        let (vx0, vy0, vz0) = (dx0 * rx + dy0 * ry + dz0 * rz, dx0 * ux + dy0 * uy + dz0 * uz, dx0 * fwx + dy0 * fwy + dz0 * fwz);
        let (dx1, dy1, dz1) = (x1 - cam_x, y1 - cam_y, z1 - cam_z);
        let (vx1, vy1, vz1) = (dx1 * rx + dy1 * ry + dz1 * rz, dx1 * ux + dy1 * uy + dz1 * uz, dx1 * fwx + dy1 * fwy + dz1 * fwz);
        let (dx2, dy2, dz2) = (x2 - cam_x, y2 - cam_y, z2 - cam_z);
        let (vx2, vy2, vz2) = (dx2 * rx + dy2 * ry + dz2 * rz, dx2 * ux + dy2 * uy + dz2 * uz, dx2 * fwx + dy2 * fwy + dz2 * fwz);

        if vz0 > 0.25 && vz1 > 0.25 && vz2 > 0.25 {
            let (w0i, w1i, w2i) = (1.0 / vz0, 1.0 / vz1, 1.0 / vz2);
            let px0 = (vx0 * proj_x * w0i * 0.5 + 0.5) * width;
            let py0 = (0.5 - vy0 * proj_y * w0i * 0.5) * height;
            let px1 = (vx1 * proj_x * w1i * 0.5 + 0.5) * width;
            let py1 = (0.5 - vy1 * proj_y * w1i * 0.5) * height;
            let px2 = (vx2 * proj_x * w2i * 0.5 + 0.5) * width;
            let py2 = (0.5 - vy2 * proj_y * w2i * 0.5) * height;
            let ar = (px1 - px0) * (py2 - py0) - (py1 - py0) * (px2 - px0);
            if ar < -1e-6 {
                let mut mn_x = px0.min(px1.min(px2)).floor() as i64;
                let mut mx_x = px0.max(px1.max(px2)).ceil() as i64;
                let mut mn_y = py0.min(py1.min(py2)).floor() as i64;
                let mut mx_y = py0.max(py1.max(py2)).ceil() as i64;
                if mx_x >= 0 && mn_x < W as i64 && mx_y >= 0 && mn_y < H as i64 {
                    if mn_x < 0 { mn_x = 0; }
                    if mx_x >= W as i64 { mx_x = W as i64 - 1; }
                    if mn_y < 0 { mn_y = 0; }
                    if mx_y >= H as i64 { mx_y = H as i64 - 1; }
                    let (e1x, e1y, e1z) = (x1 - x0, y1 - y0, z1 - z0);
                    let (e2x, e2y, e2z) = (x2 - x0, y2 - y0, z2 - z0);
                    let (nx_r, ny_r, nz_r) = (e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z, e1x * e2y - e1y * e2x);
                    let fn_l = (nx_r * nx_r + ny_r * ny_r + nz_r * nz_r).sqrt();
                    let inv_fn = if fn_l > 1e-12 { 1.0 / fn_l } else { 1.0 / 1e-12 };
                    s0x[t] = px0; s0y[t] = py0; iw0[t] = w0i;
                    s1x[t] = px1; s1y[t] = py1; iw1[t] = w1i;
                    s2x[t] = px2; s2y[t] = py2; iw2[t] = w2i;
                    fnx[t] = nx_r * inv_fn; fny[t] = ny_r * inv_fn; fnz[t] = nz_r * inv_fn;
                    inv_area[t] = 1.0 / ar;
                    t_min_x[t] = mn_x; t_max_x[t] = mx_x; t_min_y[t] = mn_y; t_max_y[t] = mx_y;
                    p0xw[t] = x0 * w0i; p0yw[t] = y0 * w0i; p0zw[t] = z0 * w0i;
                    p1xw[t] = x1 * w1i; p1yw[t] = y1 * w1i; p1zw[t] = z1 * w1i;
                    p2xw[t] = x2 * w2i; p2yw[t] = y2 * w2i; p2zw[t] = z2 * w2i;
                    t_valid[t] = 1;
                }
            }
        }
    }

    for y in 0..H {
        let gy = (1.0 - 2.0 * ((y as f64 + 0.5) / height)) / proj_y;
        let row = y * W;
        for x in 0..W {
            let gx = (2.0 * ((x as f64 + 0.5) / width) - 1.0) / proj_x;
            let (rdx_r, rdy_r, rdz_r) = (gx * rx + gy * ux + fwx, gx * ry + gy * uy + fwy, gx * rz + gy * uz + fwz);
            let inv_rd = 1.0 / (rdx_r * rdx_r + rdy_r * rdy_r + rdz_r * rdz_r).sqrt();
            let (rdx, rdy, rdz) = (rdx_r * inv_rd, rdy_r * inv_rd, rdz_r * inv_rd);
            let t_sky = clamp_f64(rdy * 0.85 + 0.15, 0.0, 1.0);
            let hz = 1.0 - clamp_f64(rdy.abs() * 4.5, 0.0, 1.0);
            let hz2 = hz * hz;
            let sd = (rdx * lx + rdy * ly + rdz * lz).max(0.0);
            let s2 = sd * sd; let s4 = s2 * s2; let s8 = s4 * s4;
            let s16 = s8 * s8; let s32 = s16 * s16; let s64 = s32 * s32;
            let sun_k = s8 * 0.18 + s64 * 1.6;
            let skr = 0.045 * (1.0 - t_sky) + 0.008 * t_sky + 0.14 * hz2 + 0.85 * sun_k;
            let skg = 0.028 * (1.0 - t_sky) + 0.014 * t_sky + 0.055 * hz2 + 0.52 * sun_k;
            let skb = 0.095 * (1.0 - t_sky) + 0.055 * t_sky + 0.13 * hz2 + 0.30 * sun_k;
            let pidx = row + x;
            skr_buf[pidx] = skr; skg_buf[pidx] = skg; skb_buf[pidx] = skb;
            fb_r[pidx] = (aces_gamma(skr) * 255.0) as u8;
            fb_g[pidx] = (aces_gamma(skg) * 255.0) as u8;
            fb_b[pidx] = (aces_gamma(skb) * 255.0) as u8;
        }
    }

    for t in 0..N_TRIS {
        if t_valid[t] == 0 { continue; }
        let (py0, py1, px0, px1) = (t_min_y[t], t_max_y[t], t_min_x[t], t_max_x[t]);
        let (x0, y0, x1, y1, x2, y2) = (s0x[t], s0y[t], s1x[t], s1y[t], s2x[t], s2y[t]);
        let (inv_a, w0i, w1i, w2i) = (inv_area[t], iw0[t], iw1[t], iw2[t]);
        let (nx, ny, nz) = (fnx[t], fny[t], fnz[t]);
        let (x0w, y0w, z0w) = (p0xw[t], p0yw[t], p0zw[t]);
        let (x1w, y1w, z1w) = (p1xw[t], p1yw[t], p1zw[t]);
        let (x2w, y2w, z2w) = (p2xw[t], p2yw[t], p2zw[t]);
        let m = mat_id[t];

        let (al_r, al_g, al_b, er, eg, eb, spec_k, rim_k) = match m {
            1 => (0.14, 0.15, 0.20, 0.0, 0.0, 0.0, 0.30, 0.10),
            2 => (0.78, 0.42, 0.14, 0.0, 0.0, 0.0, 1.90, 0.55),
            3 => (0.06, 0.72, 0.92, 0.06, 0.58, 0.85, 1.55, 0.95),
            4 => (0.88, 0.12, 0.42, 0.78, 0.09, 0.36, 1.55, 0.95),
            _ => (0.018, 0.022, 0.042, 0.0, 0.0, 0.0, 0.22, 0.08),
        };

        let ndotl = (nx * lx + ny * ly + nz * lz).max(0.0);
        let sky_amb = 0.5 + 0.5 * ny;
        let (dx21, dy21, dx02, dy02, dx10, dy10) = (x2 - x1, y2 - y1, x0 - x2, y0 - y2, x1 - x0, y1 - y0);

        for y in py0..=py1 {
            let py_f = y as f64 + 0.5;
            let (base0, base1, base2) = (dx21 * (py_f - y1), dx02 * (py_f - y2), dx10 * (py_f - y0));
            let row = y as usize * W;
            for x in px0..=px1 {
                let px_f = x as f64 + 0.5;
                let w0 = base0 - dy21 * (px_f - x1);
                let w1 = base1 - dy02 * (px_f - x2);
                let w2 = base2 - dy10 * (px_f - x0);
                if w0 <= 0.0 && w1 <= 0.0 && w2 <= 0.0 {
                    let (b0, b1, b2) = (w0 * inv_a, w1 * inv_a, w2 * inv_a);
                    let z_view = 1.0 / (b0 * w0i + b1 * w1i + b2 * w2i);
                    let pidx = row + x as usize;
                    if z_view < zbuf[pidx] {
                        zbuf[pidx] = z_view;
                        let wx = (b0 * x0w + b1 * x1w + b2 * x2w) * z_view;
                        let wy = (b0 * y0w + b1 * y1w + b2 * y2w) * z_view;
                        let wz = (b0 * z0w + b1 * z1w + b2 * z2w) * z_view;

                        let (vvx_r, vvy_r, vvz_r) = (cam_x - wx, cam_y - wy, cam_z - wz);
                        let inv_v = 1.0 / (vvx_r * vvx_r + vvy_r * vvy_r + vvz_r * vvz_r).sqrt();
                        let (vvx, vvy, vvz) = (vvx_r * inv_v, vvy_r * inv_v, vvz_r * inv_v);

                        let (hx, hy, hz_v) = (lx + vvx, ly + vvy, lz + vvz);
                        let inv_h = 1.0 / (hx * hx + hy * hy + hz_v * hz_v).sqrt();
                        let nh = ((nx * hx + ny * hy + nz * hz_v) * inv_h).max(0.0);
                        let sp2 = nh * nh; let sp4 = sp2 * sp2; let sp8 = sp4 * sp4;
                        let sp16 = sp8 * sp8; let sp32 = sp16 * sp16;

                        let f1 = 1.0 - clamp_f64(nx * vvx + ny * vvy + nz * vvz, 0.0, 1.0);
                        let f2 = f1 * f1;
                        let fresnel = f2 * f2 * f1;

                        let (p1x, p1y, p1z) = (-1.78 - wx, 0.92 - wy, 0.72 - wz);
                        let d1_sq = p1x * p1x + p1y * p1y + p1z * p1z;
                        let att1 = ((nx * p1x + ny * p1y + nz * p1z) / (d1_sq + 0.0001).sqrt()).max(0.0) / (0.28 + d1_sq * 0.72);

                        let (p2x, p2y, p2z) = (1.82 - wx, 0.86 - wy, 0.58 - wz);
                        let d2_sq = p2x * p2x + p2y * p2y + p2z * p2z;
                        let att2 = ((nx * p2x + ny * p2y + nz * p2z) / (d2_sq + 0.0001).sqrt()).max(0.0) / (0.28 + d2_sq * 0.72);

                        let mut lr = al_r * (ndotl * 1.15 + sky_amb * 0.12 + att1 * 0.18 + att2 * 2.15) + sp32 * spec_k * 1.45 + er + rim_k * 0.42 * fresnel;
                        let mut lg = al_g * (ndotl * 1.02 + sky_amb * 0.14 + att1 * 1.65 + att2 * 0.25) + sp32 * spec_k * 1.15 + eg + rim_k * 0.68 * fresnel;
                        let mut lb = al_b * (ndotl * 0.88 + sky_amb * 0.22 + att1 * 2.15 + att2 * 0.72) + sp32 * spec_k * 0.88 + eb + rim_k * 1.05 * fresnel;

                        if m == 0 || m == 1 {
                            let fx_g = (wx / 1.8 - (wx / 1.8 + 0.5).floor()).abs();
                            let fz_g = (wz / 1.8 - (wz / 1.8 + 0.5).floor()).abs();
                            if fx_g < 0.022 || fz_g < 0.022 { lr += 0.025; lg += 0.055; lb += 0.11; }
                        }

                        let fog = 1.0 / (1.0 + z_view * z_view * 0.0085);
                        let cr = lr * fog + skr_buf[pidx] * (1.0 - fog);
                        let cg = lg * fog + skg_buf[pidx] * (1.0 - fog);
                        let cb = lb * fog + skb_buf[pidx] * (1.0 - fog);

                        fb_r[pidx] = (aces_gamma(cr) * 255.0) as u8;
                        fb_g[pidx] = (aces_gamma(cg) * 255.0) as u8;
                        fb_b[pidx] = (aces_gamma(cb) * 255.0) as u8;
                    }
                }
            }
        }
    }

    let mut checksum: i64 = 0;
    for i in 0..N_PIX {
        let w = (i % 7) as i64 + 1;
        checksum += (fb_r[i] as i64 * 3 + fb_g[i] as i64 * 5 + fb_b[i] as i64 * 7) * w;
    }
    println!("{}", checksum);
}
