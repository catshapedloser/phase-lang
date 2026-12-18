#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

constexpr size_t W = 640;
constexpr size_t H = 360;
constexpr size_t N_PIX = W * H;

inline double clamp_f64(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

inline double smin(double a, double b, double k) {
    double diff = a - b;
    double abs_d = diff < 0.0 ? -diff : diff;
    double h_raw = k - abs_d;
    double h = h_raw > 0.0 ? h_raw / k : 0.0;
    double m = a < b ? a : b;
    return m - h * h * k * 0.25;
}

inline double sdf_metal(double px, double py, double pz) {
    double qx = px;
    double qy = py - 1.32;
    double qz = pz;
    double ty = 0.8 * qy - 0.6 * qz;
    double tz = 0.6 * qy + 0.8 * qz;
    double tx = 0.96 * qx - 0.28 * ty;
    double ty2 = 0.28 * qx + 0.96 * ty;
    double q_xz = std::sqrt(tx * tx + tz * tz) - 0.86;
    double d_torus = std::sqrt(q_xz * q_xz + ty2 * ty2) - 0.25;
    double d_core = std::sqrt(qx * qx + qy * qy + qz * qz) - 0.50;
    return smin(d_torus, d_core, 0.45);
}

inline double sdf_c1(double px, double py, double pz) {
    double dx = px + 1.38;
    double dy = py - 0.72;
    double dz = pz - 0.65;
    return std::sqrt(dx * dx + dy * dy + dz * dz) - 0.34;
}

inline double sdf_c2(double px, double py, double pz) {
    double dx = px - 1.42;
    double dy = py - 0.68;
    double dz = pz - 0.55;
    return std::sqrt(dx * dx + dy * dy + dz * dz) - 0.32;
}

inline double sdf_scene(double px, double py, double pz) {
    double d = py;
    double by = py - 1.32;
    double bs = px * px + by * by + pz * pz;
    if (bs > 5.76) {
        double db = std::sqrt(bs) - 2.05;
        return db < d ? db : d;
    }
    double dm = sdf_metal(px, py, pz);
    if (dm < d) d = dm;
    double d1 = sdf_c1(px, py, pz);
    if (d1 < d) d = d1;
    double d2 = sdf_c2(px, py, pz);
    if (d2 < d) d = d2;
    return d;
}

inline int64_t scene_mat(double px, double py, double pz) {
    double d = py;
    int64_t mat = 0;
    double dm = sdf_metal(px, py, pz);
    if (dm < d) { d = dm; mat = 1; }
    double d1 = sdf_c1(px, py, pz);
    if (d1 < d) { d = d1; mat = 2; }
    double d2 = sdf_c2(px, py, pz);
    if (d2 < d) { mat = 3; }
    return mat;
}

inline double aces_gamma(double x) {
    double cx = x > 0.0 ? x : 0.0;
    double num = cx * (2.51 * cx + 0.03);
    double den = cx * (2.43 * cx + 0.59) + 0.14;
    double mapped = clamp_f64(num / den, 0.0, 1.0);
    return std::sqrt(mapped);
}

inline int64_t checker_dark(double px, double pz) {
    double s = std::floor(px * 1.25) + std::floor(pz * 1.25);
    double half_s = std::floor(s * 0.5);
    double rem = s - 2.0 * half_s;
    return rem < 0.5 ? 1 : 0;
}

inline double soft_shadow(double ox, double oy, double oz, double lx, double ly, double lz) {
    double sh = 1.0;
    double st = 0.08;
    for (int i = 0; i < 6; i++) {
        double sd = sdf_scene(ox + lx * st, oy + ly * st, oz + lz * st);
        if (sd < 0.003) return 0.0;
        double cand = 8.0 * sd / st;
        if (cand < sh) sh = cand;
        st += clamp_f64(sd, 0.10, 0.85);
        if (st > 6.5) break;
    }
    return clamp_f64(sh, 0.0, 1.0);
}

inline double calc_ao(double px, double py, double pz, double nx, double ny, double nz) {
    double dd1 = sdf_scene(px + nx * 0.06, py + ny * 0.06, pz + nz * 0.06);
    double dd2 = sdf_scene(px + nx * 0.22, py + ny * 0.22, pz + nz * 0.22);
    double ao = (0.06 - dd1) + (0.22 - dd2) * 0.65;
    return clamp_f64(1.0 - 2.4 * ao, 0.08, 1.0);
}

void render_sdf(uint8_t *__restrict fb_r, uint8_t *__restrict fb_g, uint8_t *__restrict fb_b) {
    constexpr double rox = 0.0;
    constexpr double roy = 1.85;
    constexpr double roz = 4.6;

    const double fy = 1.12 - roy;
    const double fz = 0.0 - roz;
    const double inv_f = 1.0 / std::sqrt(fy * fy + fz * fz);
    const double wwy = fy * inv_f;
    const double wwz = fz * inv_f;
    const double vy = -wwz;
    const double vz = wwy;
    constexpr double fl = 1.85;

    const double inv_l = 1.0 / std::sqrt(0.58 * 0.58 + 0.72 * 0.72 + 0.38 * 0.38);
    const double lx = 0.58 * inv_l;
    const double ly = 0.72 * inv_l;
    const double lz = 0.38 * inv_l;

    for (size_t y = 0; y < H; y++) {
        double v = (360.0 - 2.0 * (static_cast<double>(y) + 0.5)) / 360.0;
        for (size_t x = 0; x < W; x++) {
            double u = (2.0 * (static_cast<double>(x) + 0.5) - 640.0) / 360.0;
            double rx = u;
            double ry = v * vy + fl * wwy;
            double rz = v * vz + fl * wwz;
            double inv_r = 1.0 / std::sqrt(rx * rx + ry * ry + rz * rz);
            double rdx = rx * inv_r;
            double rdy = ry * inv_r;
            double rdz = rz * inv_r;

            double t = 0.0;
            int64_t hit = 0;

            for (int step = 0; step < 20; step++) {
                double px = rox + rdx * t;
                double py = roy + rdy * t;
                double pz = roz + rdz * t;
                double d = sdf_scene(px, py, pz);
                if (d < 0.004) {
                    hit = 1;
                    break;
                }
                t += d;
                if (t > 14.0) break;
            }

            if (hit == 0 && rdy < -0.002) {
                double t_fl = -roy / rdy;
                if (t_fl > 0.0 && t_fl < 38.0) {
                    t = t_fl;
                    hit = 1;
                }
            }

            double t_sky = clamp_f64(rdy * 0.85 + 0.15, 0.0, 1.0);
            double ay = rdy < 0.0 ? -rdy : rdy;
            double hz = 1.0 - clamp_f64(ay * 4.5, 0.0, 1.0);
            double hz2 = hz * hz;
            double sd_raw = rdx * lx + rdy * ly + rdz * lz;
            double sd = sd_raw > 0.0 ? sd_raw : 0.0;
            double s2 = sd * sd;
            double s4 = s2 * s2;
            double s8 = s4 * s4;
            double s16 = s8 * s8;
            double s32 = s16 * s16;
            double s64 = s32 * s32;
            double sun_k = s8 * 0.18 + s64 * 1.8;

            double skr = 0.11 * (1.0 - t_sky) + 0.015 * t_sky + 0.34 * hz2 + 1.35 * sun_k;
            double skg = 0.08 * (1.0 - t_sky) + 0.030 * t_sky + 0.15 * hz2 + 0.88 * sun_k;
            double skb = 0.20 * (1.0 - t_sky) + 0.110 * t_sky + 0.22 * hz2 + 0.52 * sun_k;

            double cr = skr;
            double cg = skg;
            double cb = skb;

            double t_max = hit == 1 ? t : 14.0;
            double tc1 = clamp_f64((-1.38 - rox) * rdx + (0.72 - roy) * rdy + (0.65 - roz) * rdz, 0.0, t_max);
            double vc1x = rox + rdx * tc1 + 1.38;
            double vc1y = roy + rdy * tc1 - 0.72;
            double vc1z = roz + rdz * tc1 - 0.65;
            double g1 = 0.085 / (0.07 + (vc1x * vc1x + vc1y * vc1y + vc1z * vc1z) * 5.2);

            double tc2 = clamp_f64((1.42 - rox) * rdx + (0.68 - roy) * rdy + (0.55 - roz) * rdz, 0.0, t_max);
            double vc2x = rox + rdx * tc2 - 1.42;
            double vc2y = roy + rdy * tc2 - 0.68;
            double vc2z = roz + rdz * tc2 - 0.55;
            double g2 = 0.085 / (0.07 + (vc2x * vc2x + vc2y * vc2y + vc2z * vc2z) * 5.2);

            double glow_r = g2 * 1.65 + g1 * 0.08;
            double glow_g = g1 * 1.18 + g2 * 0.22;
            double glow_b = g1 * 1.68 + g2 * 0.62;

            if (hit == 1) {
                double px = rox + rdx * t;
                double py = roy + rdy * t;
                double pz = roz + rdz * t;

                int64_t mat = py < 0.006 ? 0 : scene_mat(px, py, pz);
                double nx = 0.0, ny = 1.0, nz = 0.0;
                if (mat != 0) {
                    double eps = 0.0012;
                    double e1 = sdf_scene(px + eps, py - eps, pz - eps);
                    double e2 = sdf_scene(px - eps, py - eps, pz + eps);
                    double e3 = sdf_scene(px - eps, py + eps, pz - eps);
                    double e4 = sdf_scene(px + eps, py + eps, pz + eps);
                    double nx_raw = e1 - e2 - e3 + e4;
                    double ny_raw = -e1 - e2 + e3 + e4;
                    double nz_raw = -e1 + e2 - e3 + e4;
                    double inv_n = 1.0 / std::sqrt(nx_raw * nx_raw + ny_raw * ny_raw + nz_raw * nz_raw);
                    nx = nx_raw * inv_n;
                    ny = ny_raw * inv_n;
                    nz = nz_raw * inv_n;
                }

                double ar = 0.44, ag = 0.43, ab = 0.47;
                double er = 0.0, eg = 0.0, eb = 0.0;
                double refl_k = 0.48, spec_k = 0.55;

                if (mat == 0) {
                    if (checker_dark(px, pz) == 1) {
                        ar = 0.035; ag = 0.042; ab = 0.068;
                    }
                } else if (mat == 1) {
                    ar = 0.88; ag = 0.58; ab = 0.30;
                    refl_k = 0.68; spec_k = 1.65;
                } else if (mat == 2) {
                    ar = 0.12; ag = 0.88; ab = 1.00;
                    er = 0.18; eg = 1.25; eb = 1.65;
                    refl_k = 0.38; spec_k = 1.30;
                } else {
                    ar = 1.00; ag = 0.22; ab = 0.54;
                    er = 1.60; eg = 0.26; eb = 0.68;
                    refl_k = 0.38; spec_k = 1.30;
                }

                double r2_xz = px * px + pz * pz;
                double sh = 1.0, occ = 1.0;
                if (mat != 0 || r2_xz < 16.0) {
                    sh = soft_shadow(px + nx * 0.01, py + ny * 0.01, pz + nz * 0.01, lx, ly, lz);
                    occ = calc_ao(px, py, pz, nx, ny, nz);
                }

                double ndotl_raw = nx * lx + ny * ly + nz * lz;
                double ndotl = ndotl_raw > 0.0 ? ndotl_raw : 0.0;

                double hx = lx - rdx;
                double hy = ly - rdy;
                double hz_v = lz - rdz;
                double inv_h = 1.0 / std::sqrt(hx * hx + hy * hy + hz_v * hz_v);
                double nh_raw = (nx * hx + ny * hy + nz * hz_v) * inv_h;
                double nh = nh_raw > 0.0 ? nh_raw : 0.0;
                double sp2 = nh * nh;
                double sp4 = sp2 * sp2;
                double sp8 = sp4 * sp4;
                double sp16 = sp8 * sp8;
                double sp32 = sp16 * sp16;

                double ndotv = clamp_f64(-(nx * rdx + ny * rdy + nz * rdz), 0.0, 1.0);
                double f1 = 1.0 - ndotv;
                double f2 = f1 * f1;
                double fresnel = f2 * f2 * f1;

                double sun_d = ndotl * sh;
                double sky_amb = (0.5 + 0.5 * ny) * occ;

                double lr = ar * (sun_d * 1.35 + sky_amb * 0.14) + sp32 * sh * spec_k * 1.4 + er;
                double lg = ag * (sun_d * 1.22 + sky_amb * 0.16) + sp32 * sh * spec_k * 1.15 + eg;
                double lb = ab * (sun_d * 1.05 + sky_amb * 0.28) + sp32 * sh * spec_k * 0.90 + eb;

                double p1x = -1.38 - px;
                double p1y = 0.72 - py;
                double p1z = 0.65 - pz;
                double d1_sq = p1x * p1x + p1y * p1y + p1z * p1z;
                double inv_p1 = 1.0 / std::sqrt(d1_sq + 0.0001);
                double nl1_raw = (nx * p1x + ny * p1y + nz * p1z) * inv_p1;
                double nl1 = nl1_raw > 0.0 ? nl1_raw : 0.0;
                double att1 = nl1 / (0.28 + d1_sq * 0.72);

                double p2x = 1.42 - px;
                double p2y = 0.68 - py;
                double p2z = 0.55 - pz;
                double d2_sq = p2x * p2x + p2y * p2y + p2z * p2z;
                double inv_p2 = 1.0 / std::sqrt(d2_sq + 0.0001);
                double nl2_raw = (nx * p2x + ny * p2y + nz * p2z) * inv_p2;
                double nl2 = nl2_raw > 0.0 ? nl2_raw : 0.0;
                double att2 = nl2 / (0.28 + d2_sq * 0.72);

                lr += ar * (att1 * 0.22 + att2 * 1.85) + 0.55 * fresnel * occ;
                lg += ag * (att1 * 1.45 + att2 * 0.30) + 0.72 * fresnel * occ;
                lb += ab * (att1 * 1.90 + att2 * 0.75) + 1.15 * fresnel * occ;

                double rdotn = rdx * nx + rdy * ny + rdz * nz;
                double refx = rdx - 2.0 * rdotn * nx;
                double refy = rdy - 2.0 * rdotn * ny;
                double refz = rdz - 2.0 * rdotn * nz;

                double rt_sky = clamp_f64(refy * 0.85 + 0.15, 0.0, 1.0);
                double ray_abs = refy < 0.0 ? -refy : refy;
                double rhz = 1.0 - clamp_f64(ray_abs * 4.5, 0.0, 1.0);
                double rhz2 = rhz * rhz;
                double rsd_raw = refx * lx + refy * ly + refz * lz;
                double rsd = rsd_raw > 0.0 ? rsd_raw : 0.0;
                double rs2 = rsd * rsd;
                double rs4 = rs2 * rs2;
                double rs8 = rs4 * rs4;
                double rs16 = rs8 * rs8;
                double rs32 = rs16 * rs16;
                double rs64 = rs32 * rs32;
                double rsun = rs8 * 0.18 + rs64 * 1.8;

                double rr = 0.11 * (1.0 - rt_sky) + 0.015 * rt_sky + 0.34 * rhz2 + 1.35 * rsun;
                double rg = 0.08 * (1.0 - rt_sky) + 0.030 * rt_sky + 0.15 * rhz2 + 0.88 * rsun;
                double rb = 0.20 * (1.0 - rt_sky) + 0.110 * rt_sky + 0.22 * rhz2 + 0.52 * rsun;

                if (refy < -0.002) {
                    double tr_fl = -py / refy;
                    if (tr_fl > 0.0 && tr_fl < 24.0) {
                        double rfx = px + refx * tr_fl;
                        double rfz = pz + refz * tr_fl;
                        if (checker_dark(rfx, rfz) == 1) {
                            rr = 0.04; rg = 0.05; rb = 0.08;
                        } else {
                            rr = 0.38; rg = 0.37; rb = 0.40;
                        }
                    }
                } else {
                    double rtc_m = clamp_f64((0.0 - px) * refx + (1.32 - py) * refy + (0.0 - pz) * refz, 0.0, 10.0);
                    double rmx = px + refx * rtc_m;
                    double rmy = py + refy * rtc_m - 1.32;
                    double rmz = pz + refz * rtc_m;
                    double rm_d2 = rmx * rmx + rmy * rmy + rmz * rmz;
                    if (rm_d2 < 1.35) {
                        double w_m = 1.0 - rm_d2 / 1.35;
                        rr = rr * (1.0 - w_m) + 0.92 * w_m;
                        rg = rg * (1.0 - w_m) + 0.62 * w_m;
                        rb = rb * (1.0 - w_m) + 0.34 * w_m;
                    }
                    double rtc1 = clamp_f64((-1.38 - px) * refx + (0.72 - py) * refy + (0.65 - pz) * refz, 0.0, 10.0);
                    double rc1x = px + refx * rtc1 + 1.38;
                    double rc1y = py + refy * rtc1 - 0.72;
                    double rc1z = pz + refz * rtc1 - 0.65;
                    double rg1 = 0.24 / (0.08 + (rc1x * rc1x + rc1y * rc1y + rc1z * rc1z) * 4.2);

                    double rtc2 = clamp_f64((1.42 - px) * refx + (0.68 - py) * refy + (0.55 - pz) * refz, 0.0, 10.0);
                    double rc2x = px + refx * rtc2 - 1.42;
                    double rc2y = py + refy * rtc2 - 0.68;
                    double rc2z = pz + refz * rtc2 - 0.55;
                    double rg2 = 0.24 / (0.08 + (rc2x * rc2x + rc2y * rc2y + rc2z * rc2z) * 4.2);

                    rr += rg2 * 1.55 + rg1 * 0.12;
                    rg += rg1 * 1.25 + rg2 * 0.22;
                    rb += rg1 * 1.65 + rg2 * 0.62;
                }

                double rmix = refl_k * (0.35 + 0.65 * fresnel);
                lr = lr * (1.0 - rmix) + rr * rmix;
                lg = lg * (1.0 - rmix) + rg * rmix;
                lb = lb * (1.0 - rmix) + rb * rmix;

                double fog = 1.0 / (1.0 + t * t * 0.0055);
                cr = lr * fog + skr * (1.0 - fog);
                cg = lg * fog + skg * (1.0 - fog);
                cb = lb * fog + skb * (1.0 - fog);
            }

            size_t idx = y * W + x;
            fb_r[idx] = static_cast<uint8_t>(aces_gamma(cr + glow_r) * 255.0);
            fb_g[idx] = static_cast<uint8_t>(aces_gamma(cg + glow_g) * 255.0);
            fb_b[idx] = static_cast<uint8_t>(aces_gamma(cb + glow_b) * 255.0);
        }
    }
}

}  // namespace

int main() {
    std::vector<uint8_t> fb_r(N_PIX), fb_g(N_PIX), fb_b(N_PIX);
    render_sdf(fb_r.data(), fb_g.data(), fb_b.data());
    int64_t checksum = 0;
    for (size_t i = 0; i < N_PIX; i++) {
        int64_t w = static_cast<int64_t>(i % 7) + 1;
        checksum += (static_cast<int64_t>(fb_r[i]) * 3 +
                     static_cast<int64_t>(fb_g[i]) * 5 +
                     static_cast<int64_t>(fb_b[i]) * 7) * w;
    }
    std::cout << checksum << '\n';
    return 0;
}
