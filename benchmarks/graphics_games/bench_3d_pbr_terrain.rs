const WIDTH: usize = 512;
const HEIGHT: usize = 256;
const N_PIXELS: usize = WIDTH * HEIGHT;
const RGB_LEN: usize = N_PIXELS * 3;

#[inline]
fn clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline]
fn abs_f64(x: f64) -> f64 {
    if x < 0.0 { -x } else { x }
}

#[inline]
fn lerp_f64(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

#[inline]
fn smoothstep_f64(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = clamp_f64((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn smooth_wave(t: f64) -> f64 {
    let f = t - t.floor();
    let u = if f < 0.5 { f * 2.0 } else { (1.0 - f) * 2.0 };
    u * u * (3.0 - 2.0 * u) * 2.0 - 1.0
}

#[inline]
fn hash2d(ix: i64, iz: i64) -> f64 {
    let mask32: i64 = 4294967295;
    let h0 = (ix.wrapping_mul(374761393).wrapping_add(iz.wrapping_mul(668265263))) & mask32;
    let h1 = ((h0 ^ (h0 >> 13)).wrapping_mul(1274126177)) & mask32;
    let h2 = (h1 ^ (h1 >> 16)) & 16777215;
    (h2 as f64) * (1.0 / 16777216.0)
}

#[inline]
fn value_noise(x: f64, z: f64) -> f64 {
    let fx_floor = x.floor();
    let fz_floor = z.floor();
    let ix = fx_floor as i64;
    let iz = fz_floor as i64;
    let fx = x - fx_floor;
    let fz = z - fz_floor;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let a = hash2d(ix, iz);
    let b = hash2d(ix + 1, iz);
    let c = hash2d(ix, iz + 1);
    let d = hash2d(ix + 1, iz + 1);

    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uz
}

#[inline]
fn fbm4(x: f64, z: f64) -> f64 {
    let mut sum = 0.0;
    let mut amp = 0.50;
    let mut freq = 1.0;
    for _ in 0..4 {
        sum += amp * value_noise(x * freq, z * freq);
        freq *= 2.03;
        amp *= 0.48;
    }
    sum
}

#[inline]
fn terrain_h(x: f64, z: f64) -> f64 {
    let cx = 1.15 * smooth_wave(z * 0.095 + 0.18) + 0.35 * smooth_wave(z * 0.21 - 0.10);
    let d_river = abs_f64(x - cx);
    let canyon_wall = smoothstep_f64(0.55, 3.65, d_river);
    let n = fbm4(x * 0.42 + 11.7, z * 0.42 + 5.3);
    let ridge = 1.0 - abs_f64(n * 2.0 - 1.0);
    let ridge2 = ridge * ridge;

    let plateau = smoothstep_f64(0.25, 0.85, canyon_wall);
    let dist_rise = smoothstep_f64(4.0, 26.0, z);
    let h_base = 0.10 + canyon_wall * 1.45 + plateau * 0.55;
    let h_detail = (0.38 + canyon_wall * 0.92 + dist_rise * 1.65) * (0.55 * n + 0.45 * ridge2);
    let h_peaks = dist_rise * canyon_wall * 1.25 * ridge2;
    h_base + h_detail + h_peaks
}

#[inline]
fn water_ripple(x: f64, z: f64) -> f64 {
    let w1 = smooth_wave(x * 1.4 + z * 0.9);
    let w2 = smooth_wave(x * 2.3 - z * 2.1 + 0.31);
    (w1 * 0.65 + w2 * 0.35) * 0.0038
}

#[inline]
fn aces_gamma(x: f64) -> f64 {
    let cx = if x > 0.0 { x } else { 0.0 };
    let num = cx * (2.51 * cx + 0.03);
    let den = cx * (2.43 * cx + 0.59) + 0.14;
    let mapped = clamp_f64(num / den, 0.0, 1.0);
    mapped.sqrt()
}

fn render_pbr_terrain(rgb: &mut [u8]) {
    let water_y = 0.46;

    let rox = 0.10;
    let roy = 2.18;
    let roz = -1.60;

    let fx = 0.02_f64;
    let fy = -0.09_f64;
    let fz = 0.995_f64;
    let inv_f = 1.0 / (fx * fx + fy * fy + fz * fz).sqrt();
    let fwdx = fx * inv_f;
    let fwdy = fy * inv_f;
    let fwdz = fz * inv_f;

    let inv_rx = 1.0 / (fwdz * fwdz + fwdx * fwdx).sqrt();
    let rgt_x = fwdz * inv_rx;
    let rgt_y = 0.0;
    let rgt_z = -fwdx * inv_rx;

    let up_x = fwdy * rgt_z - fwdz * rgt_y;
    let up_y = fwdz * rgt_x - fwdx * rgt_z;
    let up_z = fwdx * rgt_y - fwdy * rgt_x;

    let lx_raw = 0.62_f64;
    let ly_raw = 0.34_f64;
    let lz_raw = 0.71_f64;
    let inv_l = 1.0 / (lx_raw * lx_raw + ly_raw * ly_raw + lz_raw * lz_raw).sqrt();
    let lx = lx_raw * inv_l;
    let ly = ly_raw * inv_l;
    let lz = lz_raw * inv_l;

    let inv_w = 1.0 / (WIDTH as f64);
    let inv_h = 1.0 / (HEIGHT as f64);
    let aspect = (WIDTH as f64) * inv_h;
    let pi = 3.14159265358979323846;

    for idx in 0..N_PIXELS {
        let py_i = idx / WIDTH;
        let px_i = idx - py_i * WIDTH;

        let u = (((px_i as f64) + 0.5) * inv_w * 2.0 - 1.0) * aspect * 0.72;
        let v = (1.0 - ((py_i as f64) + 0.5) * inv_h * 2.0) * 0.72;

        let rdx_r = fwdx + rgt_x * u + up_x * v;
        let rdy_r = fwdy + rgt_y * u + up_y * v;
        let rdz_r = fwdz + rgt_z * u + up_z * v;
        let inv_rd = 1.0 / (rdx_r * rdx_r + rdy_r * rdy_r + rdz_r * rdz_r).sqrt();
        let rdx = rdx_r * inv_rd;
        let rdy = rdy_r * inv_rd;
        let rdz = rdz_r * inv_rd;

        let sky_t = clamp_f64(rdy * 1.15 + 0.08, 0.0, 1.0);
        let hz = 1.0 - clamp_f64(abs_f64(rdy) * 3.8, 0.0, 1.0);
        let hz2 = hz * hz;
        let sdot_raw = rdx * lx + rdy * ly + rdz * lz;
        let sdot = if sdot_raw > 0.0 { sdot_raw } else { 0.0 };
        let s2 = sdot * sdot;
        let s4 = s2 * s2;
        let s8 = s4 * s4;
        let s16 = s8 * s8;
        let s64 = s16 * s16 * s16 * s16;

        let skr = lerp_f64(0.42, 0.06, sky_t) + 0.58 * hz2 + 0.35 * s8 + 2.80 * s64;
        let skg = lerp_f64(0.32, 0.14, sky_t) + 0.30 * hz2 + 0.22 * s8 + 1.85 * s64;
        let skb = lerp_f64(0.36, 0.34, sky_t) + 0.12 * hz2 + 0.09 * s8 + 0.72 * s64;

        let mut t = 0.65;
        let mut t_prev = 0.65;
        let mut hit = false;
        for _step in 0..28 {
            let px = rox + rdx * t;
            let py = roy + rdy * t;
            let pz = roz + rdz * t;
            let h = terrain_h(px, pz);
            let surf = if h > water_y { h } else { water_y };
            if py <= surf {
                hit = true;
                break;
            }
            t_prev = t;
            let diff = py - surf;
            let mut dt = 0.22 + t * 0.055;
            if diff > 0.18 {
                let cand = diff * 0.52;
                if cand > dt {
                    dt = cand;
                }
            }
            if dt > 1.85 {
                dt = 1.85;
            }
            t += dt;
            if t > 28.0 {
                break;
            }
        }

        let mut cr = skr;
        let mut cg = skg;
        let mut cb = skb;

        if hit {
            let mut t_lo = t_prev;
            let mut t_hi = t;
            for _r in 0..3 {
                let tm = 0.5 * (t_lo + t_hi);
                let mpx = rox + rdx * tm;
                let mpy = roy + rdy * tm;
                let mpz = roz + rdz * tm;
                let mh = terrain_h(mpx, mpz);
                let msurf = if mh > water_y { mh } else { water_y };
                if mpy <= msurf {
                    t_hi = tm;
                } else {
                    t_lo = tm;
                }
            }
            t = t_hi;
            let px = rox + rdx * t;
            let pz = roz + rdz * t;
            let h = terrain_h(px, pz);
            let is_water = h <= water_y + 0.002;
            let py = if is_water { water_y } else { h };

            let (nx, ny, nz, ar, ag, ab, rough, metallic) = if is_water {
                let eps_w = 0.04;
                let wx0 = water_ripple(px - eps_w, pz);
                let wx1 = water_ripple(px + eps_w, pz);
                let wz0 = water_ripple(px, pz - eps_w);
                let wz1 = water_ripple(px, pz + eps_w);
                let wnx = wx0 - wx1;
                let wny = 2.0 * eps_w;
                let wnz = wz0 - wz1;
                let inv_wn = 1.0 / (wnx * wnx + wny * wny + wnz * wnz).sqrt();
                (wnx * inv_wn, wny * inv_wn, wnz * inv_wn, 0.03, 0.11, 0.16, 0.09, 0.02)
            } else {
                let eps = 0.018 + t * 0.0025;
                let hx0 = terrain_h(px - eps, pz);
                let hx1 = terrain_h(px + eps, pz);
                let hz0 = terrain_h(px, pz - eps);
                let hz1 = terrain_h(px, pz + eps);
                let gnx = hx0 - hx1;
                let gny = 2.0 * eps;
                let gnz = hz0 - hz1;
                let inv_gn = 1.0 / (gnx * gnx + gny * gny + gnz * gnz).sqrt();
                let n_x = gnx * inv_gn;
                let n_y = gny * inv_gn;
                let n_z = gnz * inv_gn;

                let strata = smooth_wave(py * 4.5 + value_noise(px * 0.9, pz * 0.9) * 0.7) * 0.5 + 0.5;
                let sand_k = 1.0 - smoothstep_f64(water_y + 0.02, water_y + 0.24, py);
                let cliff_k = smoothstep_f64(0.84, 0.56, n_y);
                let snow_k = smoothstep_f64(1.95, 2.55, py) * smoothstep_f64(0.50, 0.80, n_y);
                let moss_k = smoothstep_f64(0.76, 0.92, n_y)
                    * smoothstep_f64(water_y + 0.18, water_y + 0.55, py)
                    * (1.0 - smoothstep_f64(1.35, 1.85, py));

                let mut c_r = lerp_f64(0.36, 0.62, strata);
                let mut c_g = lerp_f64(0.18, 0.34, strata);
                let mut c_b = lerp_f64(0.12, 0.20, strata);
                let mut ro = lerp_f64(0.82, 0.68, strata);

                let vein = smoothstep_f64(0.82, 0.96, strata) * (1.0 - cliff_k * 0.5);
                c_r = lerp_f64(c_r, 0.82, vein * 0.45);
                c_g = lerp_f64(c_g, 0.58, vein * 0.45);
                c_b = lerp_f64(c_b, 0.26, vein * 0.45);
                let mut met = vein * 0.38;
                ro = lerp_f64(ro, 0.32, vein * 0.55);

                c_r = lerp_f64(c_r, 0.18, cliff_k * 0.72);
                c_g = lerp_f64(c_g, 0.15, cliff_k * 0.72);
                c_b = lerp_f64(c_b, 0.14, cliff_k * 0.72);
                ro = lerp_f64(ro, 0.88, cliff_k * 0.5);

                c_r = lerp_f64(c_r, 0.16, moss_k * 0.65);
                c_g = lerp_f64(c_g, 0.27, moss_k * 0.65);
                c_b = lerp_f64(c_b, 0.12, moss_k * 0.65);

                c_r = lerp_f64(c_r, 0.29, sand_k);
                c_g = lerp_f64(c_g, 0.23, sand_k);
                c_b = lerp_f64(c_b, 0.16, sand_k);
                ro = lerp_f64(ro, 0.45, sand_k);

                c_r = lerp_f64(c_r, 0.88, snow_k);
                c_g = lerp_f64(c_g, 0.90, snow_k);
                c_b = lerp_f64(c_b, 0.94, snow_k);
                ro = lerp_f64(ro, 0.42, snow_k);
                met = lerp_f64(met, 0.0, snow_k);

                (n_x, n_y, n_z, c_r, c_g, c_b, ro, met)
            };

            let mut shadow = 1.0;
            let mut st = 0.22;
            for s in 0..4 {
                let sx = px + lx * st;
                let sy = py + ly * st;
                let sz = pz + lz * st;
                let sh = terrain_h(sx, sz);
                let gap = sy - sh;
                if gap < 0.01 {
                    shadow = 0.16;
                    break;
                }
                let cand = 2.6 * gap / st;
                if cand < shadow {
                    shadow = cand;
                }
                st += 0.48 + (s as f64) * 0.35;
            }
            shadow = clamp_f64(shadow, 0.16, 1.0);

            let vx = -rdx;
            let vy = -rdy;
            let vz = -rdz;
            let hx_r = vx + lx;
            let hy_r = vy + ly;
            let hz_r = vz + lz;
            let inv_h = 1.0 / (hx_r * hx_r + hy_r * hy_r + hz_r * hz_r + 1e-12).sqrt();
            let hx = hx_r * inv_h;
            let hy = hy_r * inv_h;
            let hz_v = hz_r * inv_h;

            let ndl_raw = nx * lx + ny * ly + nz * lz;
            let ndl = if ndl_raw > 0.0 { ndl_raw } else { 0.0 };
            let ndv_raw = nx * vx + ny * vy + nz * vz;
            let ndv = if ndv_raw > 0.001 { ndv_raw } else { 0.001 };
            let ndh_raw = nx * hx + ny * hy + nz * hz_v;
            let ndh = if ndh_raw > 0.0 { ndh_raw } else { 0.0 };
            let hdv_raw = hx * vx + hy * vy + hz_v * vz;
            let hdv = clamp_f64(hdv_raw, 0.0, 1.0);

            let a = rough * rough;
            let a2 = a * a;
            let denom_d = ndh * ndh * (a2 - 1.0) + 1.0;
            let ndf = a2 / (pi * denom_d * denom_d + 1e-12);

            let k_g = (rough + 1.0) * (rough + 1.0) * 0.125;
            let g1v = ndv / (ndv * (1.0 - k_g) + k_g);
            let g1l = ndl / (ndl * (1.0 - k_g) + k_g);
            let geom = g1v * g1l;

            let f0r = lerp_f64(0.04, ar, metallic);
            let f0g = lerp_f64(0.04, ag, metallic);
            let f0b = lerp_f64(0.04, ab, metallic);
            let omh = 1.0 - hdv;
            let omh2 = omh * omh;
            let fres_k = omh2 * omh2 * omh;
            let fr = f0r + (1.0 - f0r) * fres_k;
            let fg = f0g + (1.0 - f0g) * fres_k;
            let fb = f0b + (1.0 - f0b) * fres_k;

            let spec_scale = (ndf * geom) / (4.0 * ndv * ndl + 0.001);
            let kdr = (1.0 - fr) * (1.0 - metallic) / pi;
            let kdg = (1.0 - fg) * (1.0 - metallic) / pi;
            let kdb = (1.0 - fb) * (1.0 - metallic) / pi;

            let sun_r = 4.10;
            let sun_g = 2.65;
            let sun_b = 1.45;

            let mut lr = (kdr * ar + fr * spec_scale) * sun_r * ndl * shadow;
            let mut lg = (kdg * ag + fg * spec_scale) * sun_g * ndl * shadow;
            let mut lb = (kdb * ab + fb * spec_scale) * sun_b * ndl * shadow;

            let hemi = ny * 0.5 + 0.5;
            lr += ar * lerp_f64(0.16, 0.22, hemi);
            lg += ag * lerp_f64(0.10, 0.20, hemi);
            lb += ab * lerp_f64(0.08, 0.30, hemi);

            if is_water {
                let rdn = rdx * nx + rdy * ny + rdz * nz;
                let rfx = rdx - 2.0 * rdn * nx;
                let rfy = rdy - 2.0 * rdn * ny;
                let rfz = rdz - 2.0 * rdn * nz;
                let rt = clamp_f64(rfy * 1.1 + 0.08, 0.0, 1.0);
                let rhz = 1.0 - clamp_f64(abs_f64(rfy) * 3.8, 0.0, 1.0);
                let rsd_r = rfx * lx + rfy * ly + rfz * lz;
                let rsd = if rsd_r > 0.0 { rsd_r } else { 0.0 };
                let rs2 = rsd * rsd;
                let rs4 = rs2 * rs2;
                let rs8 = rs4 * rs4;
                let rs16 = rs8 * rs8;
                let rs64 = rs16 * rs16 * rs16 * rs16;

                let ref_r = lerp_f64(0.42, 0.06, rt) + 0.58 * rhz * rhz + 2.6 * rs64;
                let ref_g = lerp_f64(0.32, 0.14, rt) + 0.30 * rhz * rhz + 1.7 * rs64;
                let ref_b = lerp_f64(0.36, 0.34, rt) + 0.12 * rhz * rhz + 0.65 * rs64;

                let omv = 1.0 - ndv;
                let omv2 = omv * omv;
                let w_fres = 0.06 + 0.88 * (omv2 * omv2 * omv);
                lr = lerp_f64(lr, ref_r, w_fres);
                lg = lerp_f64(lg, ref_g, w_fres);
                lb = lerp_f64(lb, ref_b, w_fres);
            }

            let fog = 1.0 / (1.0 + t * t * 0.0042);
            let fog_r = lerp_f64(0.42, 0.58, sdot);
            let fog_g = lerp_f64(0.32, 0.40, sdot);
            let fog_b = lerp_f64(0.36, 0.28, sdot);
            cr = lerp_f64(fog_r, lr, fog);
            cg = lerp_f64(fog_g, lg, fog);
            cb = lerp_f64(fog_b, lb, fog);
        }

        let gr = aces_gamma(cr);
        let gg = aces_gamma(cg);
        let gb = aces_gamma(cb);

        let ri = clamp_f64(gr * 255.0 + 0.5, 0.0, 255.0) as u8;
        let gi = clamp_f64(gg * 255.0 + 0.5, 0.0, 255.0) as u8;
        let bi = clamp_f64(gb * 255.0 + 0.5, 0.0, 255.0) as u8;

        let base = idx * 3;
        rgb[base] = ri;
        rgb[base + 1] = gi;
        rgb[base + 2] = bi;
    }
}

fn main() {
    let mut rgb = vec![0u8; RGB_LEN];
    render_pbr_terrain(&mut rgb);

    let mut checksum: i64 = 0;
    for idx in 0..N_PIXELS {
        let base = idx * 3;
        let r = rgb[base] as i64;
        let g = rgb[base + 1] as i64;
        let b = rgb[base + 2] as i64;
        let w = (idx % 251) as i64 + 1;
        checksum += (r * 3 + g * 5 + b * 7) * w;
    }

    println!("{}", checksum);
}
