#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline double clamp_f64(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline double abs_f64(double x) {
    return x < 0.0 ? -x : x;
}

static inline double lerp_f64(double a, double b, double t) {
    return a + (b - a) * t;
}

static inline double aces_gamma(double x) {
    double cx = x > 0.0 ? x : 0.0;
    double num = cx * (2.51 * cx + 0.03);
    double den = cx * (2.43 * cx + 0.59) + 0.14;
    double mapped = clamp_f64(num / den, 0.0, 1.0);
    return sqrt(mapped);
}

static inline double hit_sphere(
    double ox, double oy, double oz,
    double dx, double dy, double dz,
    double cx, double cy, double cz,
    double r, double t_max
) {
    double ocx = ox - cx;
    double ocy = oy - cy;
    double ocz = oz - cz;
    double b = ocx * dx + ocy * dy + ocz * dz;
    double c = ocx * ocx + ocy * ocy + ocz * ocz - r * r;
    double disc = b * b - c;
    if (disc <= 0.0) return -1.0;
    double sq = sqrt(disc);
    double t0 = -b - sq;
    if (t0 > 0.001 && t0 < t_max) return t0;
    double t1 = -b + sq;
    if (t1 > 0.001 && t1 < t_max) return t1;
    return -1.0;
}

static inline double in_shadow(
    double ox, double oy, double oz,
    double lx, double ly, double lz,
    double max_dist
) {
    if (hit_sphere(ox, oy, oz, lx, ly, lz, 0.05, 0.38, -0.55, 1.38, max_dist) > 0.0) return 0.18;
    if (hit_sphere(ox, oy, oz, lx, ly, lz, -2.05, 0.05, 0.95, 1.05, max_dist) > 0.0) return 0.58;
    if (hit_sphere(ox, oy, oz, lx, ly, lz, 2.10, -0.02, 0.55, 0.98, max_dist) > 0.0) return 0.18;
    return 1.0;
}

static inline int64_t checker_dark(double px, double pz) {
    double s = floor(px * 0.90) + floor(pz * 0.90);
    double half_s = floor(s * 0.5);
    double rem = s - 2.0 * half_s;
    return rem < 0.5 ? 1 : 0;
}

static inline double eval_sky_r(double dx, double dy, double dz) {
    double t = clamp_f64(dy * 0.85 + 0.15, 0.0, 1.0);
    double hz = 1.0 - clamp_f64(abs_f64(dy) * 4.0, 0.0, 1.0);
    double hz2 = hz * hz;
    double ld = clamp_f64(dx * 0.52 + dy * 0.68 + dz * 0.51, 0.0, 1.0);
    double l2 = ld * ld;
    double l4 = l2 * l2;
    double l8 = l4 * l4;
    double l16 = l8 * l8;
    return lerp_f64(0.10, 0.02, t) + 0.18 * hz2 + 0.42 * l16;
}

static inline double eval_sky_g(double dx, double dy, double dz) {
    double t = clamp_f64(dy * 0.85 + 0.15, 0.0, 1.0);
    double hz = 1.0 - clamp_f64(abs_f64(dy) * 4.0, 0.0, 1.0);
    double hz2 = hz * hz;
    double ld = clamp_f64(dx * 0.52 + dy * 0.68 + dz * 0.51, 0.0, 1.0);
    double l2 = ld * ld;
    double l4 = l2 * l2;
    double l8 = l4 * l4;
    double l16 = l8 * l8;
    return lerp_f64(0.13, 0.05, t) + 0.21 * hz2 + 0.36 * l16;
}

static inline double eval_sky_b(double dx, double dy, double dz) {
    double t = clamp_f64(dy * 0.85 + 0.15, 0.0, 1.0);
    double hz = 1.0 - clamp_f64(abs_f64(dy) * 4.0, 0.0, 1.0);
    double hz2 = hz * hz;
    double ld = clamp_f64(dx * 0.52 + dy * 0.68 + dz * 0.51, 0.0, 1.0);
    double l2 = ld * ld;
    double l4 = l2 * l2;
    double l8 = l4 * l4;
    double l16 = l8 * l8;
    return lerp_f64(0.22, 0.14, t) + 0.28 * hz2 + 0.30 * l16;
}

static void render_whitted_raytrace(uint8_t *fb_r, uint8_t *fb_g, uint8_t *fb_b) {
    const double floor_y = -1.0;

    const double cam_x = 0.0;
    const double cam_y = 1.05;
    const double cam_z = 5.20;

    double fx_raw = 0.0 - cam_x;
    double fy_raw = 0.30 - cam_y;
    double fz_raw = -0.35 - cam_z;
    double inv_f = 1.0 / sqrt(fx_raw * fx_raw + fy_raw * fy_raw + fz_raw * fz_raw);
    double fwd_x = fx_raw * inv_f;
    double fwd_y = fy_raw * inv_f;
    double fwd_z = fz_raw * inv_f;

    double inv_rx = 1.0 / sqrt(fwd_z * fwd_z + fwd_x * fwd_x);
    double rgt_x = -fwd_z * inv_rx;
    double rgt_y = 0.0;
    double rgt_z = fwd_x * inv_rx;

    double up_x = rgt_y * fwd_z - rgt_z * fwd_y;
    double up_y = rgt_z * fwd_x - rgt_x * fwd_z;
    double up_z = rgt_x * fwd_y - rgt_y * fwd_x;

    const double l1x = 4.8, l1y = 6.4, l1z = 4.2;
    const double l2x = -5.2, l2y = 4.2, l2z = -1.8;

    const double inv_w = 1.0 / 512.0;
    const double inv_h = 1.0 / 288.0;
    const double aspect = 512.0 * inv_h;
    const double pi = 3.14159265358979323846;
    const double f0_glass = 0.042580332409972295;

    for (size_t idx = 0; idx < 147456; ++idx) {
        size_t py_i = idx / 512;
        size_t px_i = idx - py_i * 512;

        double u = (((double)px_i + 0.5) * inv_w * 2.0 - 1.0) * aspect * 0.46;
        double v = (1.0 - ((double)py_i + 0.5) * inv_h * 2.0) * 0.46;

        double rdx_r = fwd_x + rgt_x * u + up_x * v;
        double rdy_r = fwd_y + rgt_y * u + up_y * v;
        double rdz_r = fwd_z + rgt_z * u + up_z * v;
        double inv_rd = 1.0 / sqrt(rdx_r * rdx_r + rdy_r * rdy_r + rdz_r * rdz_r);

        double ox = cam_x, oy = cam_y, oz = cam_z;
        double dx = rdx_r * inv_rd, dy = rdy_r * inv_rd, dz = rdz_r * inv_rd;

        double acc_r = 0.0, acc_g = 0.0, acc_b = 0.0;
        double tr_r = 1.0, tr_g = 1.0, tr_b = 1.0;

        for (size_t bounce = 0; bounce < 5; ++bounce) {
            double t_best = 100.0;
            int64_t hit_mat = -1;

            double ts0 = hit_sphere(ox, oy, oz, dx, dy, dz, 0.05, 0.38, -0.55, 1.38, t_best);
            if (ts0 > 0.0) { t_best = ts0; hit_mat = 1; }
            double ts1 = hit_sphere(ox, oy, oz, dx, dy, dz, -2.05, 0.05, 0.95, 1.05, t_best);
            if (ts1 > 0.0) { t_best = ts1; hit_mat = 2; }
            double ts2 = hit_sphere(ox, oy, oz, dx, dy, dz, 2.10, -0.02, 0.55, 0.98, t_best);
            if (ts2 > 0.0) { t_best = ts2; hit_mat = 3; }
            double ts3 = hit_sphere(ox, oy, oz, dx, dy, dz, -0.85, 2.25, -2.65, 0.58, t_best);
            if (ts3 > 0.0) { t_best = ts3; hit_mat = 4; }

            if (abs_f64(dy) > 0.0001) {
                double tf = (floor_y - oy) / dy;
                if (tf > 0.001 && tf < t_best) {
                    t_best = tf;
                    hit_mat = 0;
                }
            }

            if (hit_mat < 0) {
                acc_r += tr_r * eval_sky_r(dx, dy, dz);
                acc_g += tr_g * eval_sky_g(dx, dy, dz);
                acc_b += tr_b * eval_sky_b(dx, dy, dz);
                break;
            }

            double hx = ox + dx * t_best;
            double hy = oy + dy * t_best;
            double hz = oz + dz * t_best;

            double nx = 0.0, ny = 1.0, nz = 0.0;
            if (hit_mat == 1) {
                double inv_n = 1.0 / 1.38;
                nx = (hx - 0.05) * inv_n; ny = (hy - 0.38) * inv_n; nz = (hz + 0.55) * inv_n;
            } else if (hit_mat == 2) {
                double inv_n = 1.0 / 1.05;
                nx = (hx + 2.05) * inv_n; ny = (hy - 0.05) * inv_n; nz = (hz - 0.95) * inv_n;
            } else if (hit_mat == 3) {
                double inv_n = 1.0 / 0.98;
                nx = (hx - 2.10) * inv_n; ny = (hy + 0.02) * inv_n; nz = (hz - 0.55) * inv_n;
            } else if (hit_mat == 4) {
                double inv_n = 1.0 / 0.58;
                nx = (hx + 0.85) * inv_n; ny = (hy - 2.25) * inv_n; nz = (hz + 2.65) * inv_n;
            }

            double vx = -dx, vy = -dy, vz = -dz;

            if (hit_mat == 4) {
                double ndv_e = clamp_f64(nx * vx + ny * vy + nz * vz, 0.0, 1.0);
                double rim = 1.0 - ndv_e;
                acc_r += tr_r * lerp_f64(1.40, 3.80, rim);
                acc_g += tr_g * lerp_f64(3.40, 2.10, rim);
                acc_b += tr_b * lerp_f64(4.20, 0.55, rim);
                break;
            }

            if (hit_mat == 2) {
                double rdn_g = dx * nx + dy * ny + dz * nz;
                int64_t entering = rdn_g < 0.0 ? 1 : 0;
                double nex = entering ? nx : -nx;
                double ney = entering ? ny : -ny;
                double nez = entering ? nz : -nz;
                double eta = entering ? (1.0 / 1.52) : 1.52;

                double cos_i = clamp_f64(-(dx * nex + dy * ney + dz * nez), 0.0, 1.0);
                double omc = 1.0 - cos_i;
                double omc2 = omc * omc;
                double fres = f0_glass + (1.0 - f0_glass) * (omc2 * omc2 * omc);

                double rdn_eff = dx * nex + dy * ney + dz * nez;
                double rfx = dx - 2.0 * rdn_eff * nex;
                double rfy = dy - 2.0 * rdn_eff * ney;
                double rfz = dz - 2.0 * rdn_eff * nez;

                double sr = eval_sky_r(rfx, rfy, rfz);
                double sg = eval_sky_g(rfx, rfy, rfz);
                double sb = eval_sky_b(rfx, rfy, rfz);

                double l1dx_g = l1x - hx, l1dy_g = l1y - hy, l1dz_g = l1z - hz;
                double inv_l1g = 1.0 / sqrt(l1dx_g * l1dx_g + l1dy_g * l1dy_g + l1dz_g * l1dz_g);
                double rdl1 = clamp_f64((rfx * l1dx_g + rfy * l1dy_g + rfz * l1dz_g) * inv_l1g, 0.0, 1.0);
                double sg2 = rdl1 * rdl1;
                double sg4 = sg2 * sg2;
                double sg8 = sg4 * sg4;
                double sg16 = sg8 * sg8;
                double sg32 = sg16 * sg16;
                double spec_g = sg32 * 2.8;

                acc_r += tr_r * (fres * sr + spec_g * 1.1);
                acc_g += tr_g * (fres * sg + spec_g * 1.05);
                acc_b += tr_b * (fres * sb + spec_g * 1.0);

                double k_tir = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
                if (k_tir < 0.0) {
                    ox = hx + nex * 0.002; oy = hy + ney * 0.002; oz = hz + nez * 0.002;
                    dx = rfx; dy = rfy; dz = rfz;
                } else {
                    double sq_k = sqrt(k_tir);
                    double coeff = eta * cos_i - sq_k;
                    double tx_r = eta * dx + coeff * nex;
                    double ty_r = eta * dy + coeff * ney;
                    double tz_r = eta * dz + coeff * nez;
                    double inv_t = 1.0 / sqrt(tx_r * tx_r + ty_r * ty_r + tz_r * tz_r);
                    ox = hx - nex * 0.002; oy = hy - ney * 0.002; oz = hz - nez * 0.002;
                    dx = tx_r * inv_t; dy = ty_r * inv_t; dz = tz_r * inv_t;
                }
                double att = 1.0 - fres * 0.45;
                tr_r *= att * 0.93;
                tr_g *= att * 0.97;
                tr_b *= att * 1.00;
            } else {
                double ar = 0.72, ag = 0.70, ab = 0.66;
                double rough = 0.30, metallic = 0.0, refl_k = 0.24;

                if (hit_mat == 0) {
                    if (checker_dark(hx, hz) == 1) {
                        ar = 0.06; ag = 0.08; ab = 0.12; rough = 0.22; refl_k = 0.32;
                    } else {
                        ar = 0.62; ag = 0.61; ab = 0.58; rough = 0.36; refl_k = 0.18;
                    }
                } else if (hit_mat == 1) {
                    ar = 0.95; ag = 0.76; ab = 0.36; rough = 0.08; metallic = 0.95; refl_k = 0.84;
                } else {
                    ar = 0.92; ag = 0.24; ab = 0.26; rough = 0.44; metallic = 0.05; refl_k = 0.14;
                }

                double ndv_r = nx * vx + ny * vy + nz * vz;
                double ndv = ndv_r > 0.001 ? ndv_r : 0.001;

                double l1dx_r = l1x - hx, l1dy_r = l1y - hy, l1dz_r = l1z - hz;
                double d1_sq = l1dx_r * l1dx_r + l1dy_r * l1dy_r + l1dz_r * l1dz_r;
                double d1 = sqrt(d1_sq);
                double inv_d1 = 1.0 / d1;
                double l1dx = l1dx_r * inv_d1, l1dy = l1dy_r * inv_d1, l1dz = l1dz_r * inv_d1;

                double sh1 = in_shadow(hx + nx * 0.003, hy + ny * 0.003, hz + nz * 0.003, l1dx, l1dy, l1dz, d1);
                double ndl1_r = nx * l1dx + ny * l1dy + nz * l1dz;
                double ndl1 = ndl1_r > 0.0 ? ndl1_r : 0.0;

                double h1x_r = vx + l1dx, h1y_r = vy + l1dy, h1z_r = vz + l1dz;
                double inv_h1 = 1.0 / sqrt(h1x_r * h1x_r + h1y_r * h1y_r + h1z_r * h1z_r + 0.000000000001);
                double ndh1_r = (nx * h1x_r + ny * h1y_r + nz * h1z_r) * inv_h1;
                double ndh1 = ndh1_r > 0.0 ? ndh1_r : 0.0;

                double a_r = rough * rough;
                double a2 = a_r * a_r;
                double den1 = ndh1 * ndh1 * (a2 - 1.0) + 1.0;
                double ndf1 = a2 / (pi * den1 * den1 + 0.000000000001);
                double kg = (rough + 1.0) * (rough + 1.0) * 0.125;
                double g1 = (ndv / (ndv * (1.0 - kg) + kg)) * (ndl1 / (ndl1 * (1.0 - kg) + kg));
                double spec1 = (ndf1 * g1) / (4.0 * ndv * ndl1 + 0.001);
                double att1 = 38.0 / (1.0 + d1_sq * 0.18);

                double l2dx_r = l2x - hx, l2dy_r = l2y - hy, l2dz_r = l2z - hz;
                double d2_sq = l2dx_r * l2dx_r + l2dy_r * l2dy_r + l2dz_r * l2dz_r;
                double d2 = sqrt(d2_sq);
                double inv_d2 = 1.0 / d2;
                double l2dx = l2dx_r * inv_d2, l2dy = l2dy_r * inv_d2, l2dz = l2dz_r * inv_d2;

                double sh2 = in_shadow(hx + nx * 0.003, hy + ny * 0.003, hz + nz * 0.003, l2dx, l2dy, l2dz, d2);
                double ndl2_r = nx * l2dx + ny * l2dy + nz * l2dz;
                double ndl2 = ndl2_r > 0.0 ? ndl2_r : 0.0;

                double h2x_r = vx + l2dx, h2y_r = vy + l2dy, h2z_r = vz + l2dz;
                double inv_h2 = 1.0 / sqrt(h2x_r * h2x_r + h2y_r * h2y_r + h2z_r * h2z_r + 0.000000000001);
                double ndh2_r = (nx * h2x_r + ny * h2y_r + nz * h2z_r) * inv_h2;
                double ndh2 = ndh2_r > 0.0 ? ndh2_r : 0.0;

                double den2 = ndh2 * ndh2 * (a2 - 1.0) + 1.0;
                double ndf2 = a2 / (pi * den2 * den2 + 0.000000000001);
                double g2 = (ndv / (ndv * (1.0 - kg) + kg)) * (ndl2 / (ndl2 * (1.0 - kg) + kg));
                double spec2 = (ndf2 * g2) / (4.0 * ndv * ndl2 + 0.001);
                double att2 = 22.0 / (1.0 + d2_sq * 0.22);

                double f0r = lerp_f64(0.04, ar, metallic);
                double f0g = lerp_f64(0.04, ag, metallic);
                double f0b = lerp_f64(0.04, ab, metallic);
                double omv = 1.0 - ndv;
                double omv2 = omv * omv;
                double fk = omv2 * omv2 * omv;
                double fr = f0r + (1.0 - f0r) * fk;
                double fg = f0g + (1.0 - f0g) * fk;
                double fb = f0b + (1.0 - f0b) * fk;

                double kdr = (1.0 - fr) * (1.0 - metallic) / pi;
                double kdg = (1.0 - fg) * (1.0 - metallic) / pi;
                double kdb = (1.0 - fb) * (1.0 - metallic) / pi;

                double lr = (kdr * ar + fr * spec1) * 1.15 * att1 * ndl1 * sh1;
                double lg = (kdg * ag + fg * spec1) * 0.96 * att1 * ndl1 * sh1;
                double lb = (kdb * ab + fb * spec1) * 0.74 * att1 * ndl1 * sh1;

                lr += (kdr * ar + fr * spec2) * 0.42 * att2 * ndl2 * sh2;
                lg += (kdg * ag + fg * spec2) * 0.72 * att2 * ndl2 * sh2;
                lb += (kdb * ab + fb * spec2) * 1.12 * att2 * ndl2 * sh2;

                double ex_d = -0.85 - hx, ey_d = 2.25 - hy, ez_d = -2.65 - hz;
                double de_sq = ex_d * ex_d + ey_d * ey_d + ez_d * ez_d;
                double inv_de = 1.0 / sqrt(de_sq + 0.001);
                double ndle_r = (nx * ex_d + ny * ey_d + nz * ez_d) * inv_de;
                double ndle = ndle_r > 0.0 ? ndle_r : 0.0;
                double att_e = ndle / (0.35 + de_sq * 0.55);
                lr += ar * att_e * 0.55;
                lg += ag * att_e * 1.10;
                lb += ab * att_e * 1.45;

                double hemi = ny * 0.5 + 0.5;
                lr += ar * lerp_f64(0.06, 0.14, hemi);
                lg += ag * lerp_f64(0.07, 0.16, hemi);
                lb += ab * lerp_f64(0.10, 0.22, hemi);

                if (hit_mat == 0) {
                    double fog = 1.0 / (1.0 + t_best * t_best * 0.0045);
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

                if (tr_r < 0.01 && tr_g < 0.01 && tr_b < 0.01) {
                    break;
                }

                double rdn = dx * nx + dy * ny + dz * nz;
                ox = hx + nx * 0.002; oy = hy + ny * 0.002; oz = hz + nz * 0.002;
                dx = dx - 2.0 * rdn * nx;
                dy = dy - 2.0 * rdn * ny;
                dz = dz - 2.0 * rdn * nz;
            }
        }

        fb_r[idx] = (uint8_t)clamp_f64(aces_gamma(acc_r) * 255.0 + 0.5, 0.0, 255.0);
        fb_g[idx] = (uint8_t)clamp_f64(aces_gamma(acc_g) * 255.0 + 0.5, 0.0, 255.0);
        fb_b[idx] = (uint8_t)clamp_f64(aces_gamma(acc_b) * 255.0 + 0.5, 0.0, 255.0);
    }
}

int main(int argc, char **argv) {
    uint8_t *fb_r = (uint8_t *)malloc(147456);
    uint8_t *fb_g = (uint8_t *)malloc(147456);
    uint8_t *fb_b = (uint8_t *)malloc(147456);
    if (!fb_r || !fb_g || !fb_b) return 1;

    render_whitted_raytrace(fb_r, fb_g, fb_b);

    int emit_ppm = (argc > 1 && strcmp(argv[1], "--ppm") == 0);
    if (emit_ppm) {
        FILE *f = fopen("demo_whitted_raytrace.ppm", "wb");
        if (f) {
            fprintf(f, "P6\n512 288\n255\n");
            for (size_t i = 0; i < 147456; ++i) {
                fputc(fb_r[i], f);
                fputc(fb_g[i], f);
                fputc(fb_b[i], f);
            }
            fclose(f);
        }
    }

    int64_t checksum = 0;
    for (size_t idx = 0; idx < 147456; ++idx) {
        size_t py_i = idx / 512;
        size_t px_i = idx - py_i * 512;
        int64_t w = (int64_t)((py_i * 31 + px_i * 17) & 255) + 1;
        checksum += ((int64_t)fb_r[idx] * 3 + (int64_t)fb_g[idx] * 5 + (int64_t)fb_b[idx] * 7) * w;
    }
    printf("checksum=%lld\n", (long long)checksum);

    free(fb_r);
    free(fb_g);
    free(fb_b);
    return 0;
}
