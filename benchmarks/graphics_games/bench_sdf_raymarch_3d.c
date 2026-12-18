#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline double clamp01(double x) {
    double a = x < 0.0 ? 0.0 : x;
    return a > 1.0 ? 1.0 : a;
}

static inline double fmax2(double a, double b) { return a > b ? a : b; }
static inline double fmin2(double a, double b) { return a < b ? a : b; }
static inline double fabs_f64(double x) { return x < 0.0 ? -x : x; }

static inline double smin_poly(double a, double b, double k) {
    double diff = fabs_f64(a - b);
    double h = fmax2(k - diff, 0.0) / k;
    return fmin2(a, b) - h * h * k * 0.25;
}

static inline double sd_sphere(double px, double py, double pz, double cx, double cy, double cz, double r) {
    double dx = px - cx;
    double dy = py - cy;
    double dz = pz - cz;
    return sqrt(dx * dx + dy * dy + dz * dz) - r;
}

static inline double sd_torus(double px, double py, double pz, double r_maj, double r_min) {
    double qx = sqrt(px * px + pz * pz) - r_maj;
    return sqrt(qx * qx + py * py) - r_min;
}

static inline double map_obj(double px, double py, double pz) {
    double d_core = sd_sphere(px, py, pz, 0.0, 0.15, 0.0, 0.78);
    double ty = (py - 0.15) * 0.8660254 - pz * 0.5;
    double tz = (py - 0.15) * 0.5 + pz * 0.8660254;
    double d_torus = sd_torus(px, ty, tz, 1.15, 0.24);
    return smin_poly(d_core, d_torus, 0.36);
}

static inline double map_scene(double px, double py, double pz) {
    double d_plane = py + 1.0;
    double d_obj = map_obj(px, py, pz);
    return fmin2(d_plane, d_obj);
}

static inline double aces_tonemap(double x) {
    double num = x * (2.51 * x + 0.03);
    double den = x * (2.43 * x + 0.59) + 0.14;
    return clamp01(num / den);
}

int main(int argc, char **argv) {
    const size_t w = 512;
    const size_t h = 512;
    const size_t max_steps = 20;
    const size_t shadow_steps = 5;

    const char *ppm_path = NULL;
    if (argc >= 3 && strcmp(argv[1], "--ppm") == 0) {
        ppm_path = argv[2];
    }
    unsigned char *rgb_buf = NULL;
    if (ppm_path) {
        rgb_buf = (unsigned char *)malloc(w * h * 3);
    }

    const double ro_x = 0.0;
    const double ro_y = 1.05;
    const double ro_z = -3.45;

    const double f_len = sqrt(1.00 * 1.00 + 3.45 * 3.45);
    const double fw_y = -1.00 / f_len;
    const double fw_z = 3.45 / f_len;
    const double up_y = fw_z;
    const double up_z = -fw_y;

    const double l_len = sqrt(0.60 * 0.60 + 0.85 * 0.85 + 0.55 * 0.55);
    const double lx = 0.60 / l_len;
    const double ly = 0.85 / l_len;
    const double lz = -0.55 / l_len;

    int64_t *row_chk = (int64_t *)malloc(h * sizeof(int64_t));
    if (!row_chk) return 1;

    for (size_t py = 0; py < h; ++py) {
        double v = 1.0 - (((double)py + 0.5) / 512.0) * 2.0;
        int64_t line_sum = 0;

        for (size_t px = 0; px < w; ++px) {
            double u = (((double)px + 0.5) / 512.0) * 2.0 - 1.0;

            double rx_raw = u;
            double ry_raw = v * up_y + 1.65 * fw_y;
            double rz_raw = v * up_z + 1.65 * fw_z;
            double r_inv = 1.0 / sqrt(rx_raw * rx_raw + ry_raw * ry_raw + rz_raw * rz_raw);
            double rdx = rx_raw * r_inv;
            double rdy = ry_raw * r_inv;
            double rdz = rz_raw * r_inv;

            double t = 0.8;
            int64_t hit = 0;
            size_t step = 0;
            while (step < max_steps) {
                double pos_x = ro_x + rdx * t;
                double pos_y = ro_y + rdy * t;
                double pos_z = ro_z + rdz * t;
                double d = map_scene(pos_x, pos_y, pos_z);
                if (d < 0.003) {
                    hit = 1;
                    step = max_steps;
                } else {
                    t = t + d;
                    if (t > 11.0) {
                        step = max_steps;
                    } else {
                        step = step + 1;
                    }
                }
            }

            double sky_t = clamp01(rdy * 0.5 + 0.5);
            double sky_r = 0.58 * (1.0 - sky_t) + 0.06 * sky_t;
            double sky_g = 0.68 * (1.0 - sky_t) + 0.14 * sky_t;
            double sky_b = 0.86 * (1.0 - sky_t) + 0.34 * sky_t;

            double col_r = sky_r;
            double col_g = sky_g;
            double col_b = sky_b;

            if (hit == 1) {
                double hx = ro_x + rdx * t;
                double hy = ro_y + rdy * t;
                double hz = ro_z + rdz * t;

                double eps = 0.0015;
                double d1 = map_scene(hx + eps, hy - eps, hz - eps);
                double d2 = map_scene(hx - eps, hy - eps, hz + eps);
                double d3 = map_scene(hx - eps, hy + eps, hz - eps);
                double d4 = map_scene(hx + eps, hy + eps, hz + eps);
                double nx_r = d1 - d2 - d3 + d4;
                double ny_r = -d1 - d2 + d3 + d4;
                double nz_r = -d1 + d2 - d3 + d4;
                double n_inv = 1.0 / sqrt(nx_r * nx_r + ny_r * ny_r + nz_r * nz_r + 1e-12);
                double nx = nx_r * n_inv;
                double ny = ny_r * n_inv;
                double nz = nz_r * n_inv;

                double sh = 1.0;
                double st = 0.06;
                size_t s_step = 0;
                while (s_step < shadow_steps) {
                    double sh_d = map_scene(hx + lx * st, hy + ly * st, hz + lz * st);
                    if (sh_d < 0.002) {
                        sh = 0.0;
                        s_step = shadow_steps;
                    } else {
                        double pen = 10.0 * sh_d / st;
                        sh = fmin2(sh, pen);
                        st = st + fmax2(sh_d, 0.08);
                        if (st > 4.5) {
                            s_step = shadow_steps;
                        } else {
                            s_step = s_step + 1;
                        }
                    }
                }
                sh = clamp01(sh);

                double ao1 = 0.10;
                double ao2 = 0.28;
                double occ1 = ao1 - map_scene(hx + nx * ao1, hy + ny * ao1, hz + nz * ao1);
                double occ2 = ao2 - map_scene(hx + nx * ao2, hy + ny * ao2, hz + nz * ao2);
                double ao = clamp01(1.0 - 2.4 * (occ1 + 0.65 * occ2));

                double d_pl = hy + 1.0;
                double d_ob = map_obj(hx, hy, hz);
                double alb_r, alb_g, alb_b, spec_pow;
                if (d_pl < d_ob + 0.002) {
                    int64_t cx = hx >= 0.0 ? (int64_t)(hx * 1.25) : ((int64_t)(hx * 1.25) - 1);
                    int64_t cz = hz >= 0.0 ? (int64_t)(hz * 1.25) : ((int64_t)(hz * 1.25) - 1);
                    int64_t chk_tile = (cx + cz) & 1;
                    if (chk_tile == 0) {
                        alb_r = 0.34; alb_g = 0.37; alb_b = 0.43;
                    } else {
                        alb_r = 0.17; alb_g = 0.19; alb_b = 0.24;
                    }
                    spec_pow = 0.12;
                } else {
                    double blend_k = clamp01(hy * 0.55 + 0.45);
                    alb_r = 0.08 * (1.0 - blend_k) + 0.96 * blend_k;
                    alb_g = 0.54 * (1.0 - blend_k) + 0.38 * blend_k;
                    alb_b = 0.72 * (1.0 - blend_k) + 0.14 * blend_k;
                    spec_pow = 0.65;
                }

                double ndotl = clamp01(nx * lx + ny * ly + nz * lz);
                double hfx = lx - rdx;
                double hfy = ly - rdy;
                double hfz = lz - rdz;
                double hf_inv = 1.0 / sqrt(hfx * hfx + hfy * hfy + hfz * hfz + 1e-12);
                double ndoth = clamp01(nx * hfx * hf_inv + ny * hfy * hf_inv + nz * hfz * hf_inv);
                double s2 = ndoth * ndoth;
                double s4 = s2 * s2;
                double s8 = s4 * s4;
                double s16 = s8 * s8;
                double spec = s16 * s16 * spec_pow * sh;

                double sky_fill = clamp01(0.5 + 0.5 * ny) * ao;
                double bounce = clamp01(-ny) * ao * 0.25;
                double ndotv = clamp01(-(nx * rdx + ny * rdy + nz * rdz));
                double f1 = 1.0 - ndotv;
                double fresnel = f1 * f1 * f1 * ao * 0.35;

                double lit_r = alb_r * (1.65 * ndotl * sh + 0.32 * sky_fill + 0.28 * bounce) + spec * 1.15 + fresnel * 0.35;
                double lit_g = alb_g * (1.55 * ndotl * sh + 0.42 * sky_fill + 0.22 * bounce) + spec * 1.08 + fresnel * 0.55;
                double lit_b = alb_b * (1.38 * ndotl * sh + 0.64 * sky_fill + 0.18 * bounce) + spec * 0.95 + fresnel * 0.78;

                double fog = clamp01((t - 2.2) / 7.5);
                double fog2 = fog * fog;
                col_r = lit_r * (1.0 - fog2) + sky_r * fog2;
                col_g = lit_g * (1.0 - fog2) + sky_g * fog2;
                col_b = lit_b * (1.0 - fog2) + sky_b * fog2;
            }

            double tr = sqrt(aces_tonemap(col_r));
            double tg = sqrt(aces_tonemap(col_g));
            double tb = sqrt(aces_tonemap(col_b));

            int64_t r8 = (int64_t)(tr * 255.0);
            int64_t g8 = (int64_t)(tg * 255.0);
            int64_t b8 = (int64_t)(tb * 255.0);
            line_sum += r8 * 3 + g8 * 5 + b8 * 7;

            if (rgb_buf) {
                size_t idx = (py * w + px) * 3;
                rgb_buf[idx + 0] = (unsigned char)r8;
                rgb_buf[idx + 1] = (unsigned char)g8;
                rgb_buf[idx + 2] = (unsigned char)b8;
            }
        }
        row_chk[py] = line_sum;
    }

    int64_t total_chk = 0;
    for (size_t py = 0; py < h; ++py) {
        total_chk += row_chk[py];
    }
    printf("%lld\n", (long long)total_chk);

    if (rgb_buf && ppm_path) {
        FILE *fp = fopen(ppm_path, "wb");
        if (fp) {
            fprintf(fp, "P6\n%zu %zu\n255\n", w, h);
            fwrite(rgb_buf, 1, w * h * 3, fp);
            fclose(fp);
        }
        free(rgb_buf);
    }
    free(row_chk);
    return 0;
}
