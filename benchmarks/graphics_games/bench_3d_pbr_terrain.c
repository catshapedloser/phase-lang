#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define WIDTH 512
#define HEIGHT 256
#define N_PIXELS (WIDTH * HEIGHT)
#define RGB_LEN (N_PIXELS * 3)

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

static inline double smoothstep_f64(double edge0, double edge1, double x) {
    double t = clamp_f64((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

static inline double smooth_wave(double t) {
    double f = t - floor(t);
    double u = f < 0.5 ? f * 2.0 : (1.0 - f) * 2.0;
    return u * u * (3.0 - 2.0 * u) * 2.0 - 1.0;
}

static inline double hash2d(int64_t ix, int64_t iz) {
    int64_t mask32 = 4294967295LL;
    int64_t h0 = (ix * 374761393LL + iz * 668265263LL) & mask32;
    int64_t h1 = ((h0 ^ (h0 >> 13)) * 1274126177LL) & mask32;
    int64_t h2 = (h1 ^ (h1 >> 16)) & 16777215LL;
    return (double)h2 * (1.0 / 16777216.0);
}

static inline double value_noise(double x, double z) {
    double fx_floor = floor(x);
    double fz_floor = floor(z);
    int64_t ix = (int64_t)fx_floor;
    int64_t iz = (int64_t)fz_floor;
    double fx = x - fx_floor;
    double fz = z - fz_floor;
    double ux = fx * fx * (3.0 - 2.0 * fx);
    double uz = fz * fz * (3.0 - 2.0 * fz);

    double a = hash2d(ix, iz);
    double b = hash2d(ix + 1, iz);
    double c = hash2d(ix, iz + 1);
    double d = hash2d(ix + 1, iz + 1);

    double ab = a + (b - a) * ux;
    double cd = c + (d - c) * ux;
    return ab + (cd - ab) * uz;
}

static inline double fbm4(double x, double z) {
    double sum = 0.0;
    double amp = 0.50;
    double freq = 1.0;
    for (int i = 0; i < 4; i++) {
        sum += amp * value_noise(x * freq, z * freq);
        freq *= 2.03;
        amp *= 0.48;
    }
    return sum;
}

static inline double terrain_h(double x, double z) {
    double cx = 1.15 * smooth_wave(z * 0.095 + 0.18) + 0.35 * smooth_wave(z * 0.21 - 0.10);
    double d_river = abs_f64(x - cx);
    double canyon_wall = smoothstep_f64(0.55, 3.65, d_river);
    double n = fbm4(x * 0.42 + 11.7, z * 0.42 + 5.3);
    double ridge = 1.0 - abs_f64(n * 2.0 - 1.0);
    double ridge2 = ridge * ridge;

    double plateau = smoothstep_f64(0.25, 0.85, canyon_wall);
    double dist_rise = smoothstep_f64(4.0, 26.0, z);
    double h_base = 0.10 + canyon_wall * 1.45 + plateau * 0.55;
    double h_detail = (0.38 + canyon_wall * 0.92 + dist_rise * 1.65) * (0.55 * n + 0.45 * ridge2);
    double h_peaks = dist_rise * canyon_wall * 1.25 * ridge2;
    return h_base + h_detail + h_peaks;
}

static inline double water_ripple(double x, double z) {
    double w1 = smooth_wave(x * 1.4 + z * 0.9);
    double w2 = smooth_wave(x * 2.3 - z * 2.1 + 0.31);
    return (w1 * 0.65 + w2 * 0.35) * 0.0038;
}

static inline double aces_gamma(double x) {
    double cx = x > 0.0 ? x : 0.0;
    double num = cx * (2.51 * cx + 0.03);
    double den = cx * (2.43 * cx + 0.59) + 0.14;
    double mapped = clamp_f64(num / den, 0.0, 1.0);
    return sqrt(mapped);
}

static void render_pbr_terrain(uint8_t *rgb) {
    const double water_y = 0.46;

    // Camera overlooking the canyon
    const double rox = 0.10;
    const double roy = 2.18;
    const double roz = -1.60;

    // Camera basis (looking slightly down and forward along +Z)
    const double fx = 0.02;
    const double fy = -0.09;
    const double fz = 0.995;
    const double inv_f = 1.0 / sqrt(fx * fx + fy * fy + fz * fz);
    const double fwdx = fx * inv_f;
    const double fwdy = fy * inv_f;
    const double fwdz = fz * inv_f;

    // right = normalize(cross(world_up=(0,1,0), fwd)) = normalize(fwdz, 0, -fwdx)
    const double inv_rx = 1.0 / sqrt(fwdz * fwdz + fwdx * fwdx);
    const double rgt_x = fwdz * inv_rx;
    const double rgt_y = 0.0;
    const double rgt_z = -fwdx * inv_rx;

    // up = cross(fwd, right) so +up points toward +Y
    const double up_x = fwdy * rgt_z - fwdz * rgt_y;
    const double up_y = fwdz * rgt_x - fwdx * rgt_z;
    const double up_z = fwdx * rgt_y - fwdy * rgt_x;

    // Golden-hour sun direction (right-forward, low elevation)
    const double lx_raw = 0.62;
    const double ly_raw = 0.34;
    const double lz_raw = 0.71;
    const double inv_l = 1.0 / sqrt(lx_raw * lx_raw + ly_raw * ly_raw + lz_raw * lz_raw);
    const double lx = lx_raw * inv_l;
    const double ly = ly_raw * inv_l;
    const double lz = lz_raw * inv_l;

    const double inv_w = 1.0 / (double)WIDTH;
    const double inv_h = 1.0 / (double)HEIGHT;
    const double aspect = (double)WIDTH * inv_h;
    const double pi = 3.14159265358979323846;

    for (int idx = 0; idx < N_PIXELS; idx++) {
        int py_i = idx / WIDTH;
        int px_i = idx - py_i * WIDTH;

        double u = (((double)px_i + 0.5) * inv_w * 2.0 - 1.0) * aspect * 0.72;
        double v = (1.0 - ((double)py_i + 0.5) * inv_h * 2.0) * 0.72;

        double rdx_r = fwdx + rgt_x * u + up_x * v;
        double rdy_r = fwdy + rgt_y * u + up_y * v;
        double rdz_r = fwdz + rgt_z * u + up_z * v;
        double inv_rd = 1.0 / sqrt(rdx_r * rdx_r + rdy_r * rdy_r + rdz_r * rdz_r);
        double rdx = rdx_r * inv_rd;
        double rdy = rdy_r * inv_rd;
        double rdz = rdz_r * inv_rd;

        // Sky gradient (golden-hour horizon fading to deep twilight blue zenith)
        double sky_t = clamp_f64(rdy * 1.15 + 0.08, 0.0, 1.0);
        double hz = 1.0 - clamp_f64(abs_f64(rdy) * 3.8, 0.0, 1.0);
        double hz2 = hz * hz;
        double sdot_raw = rdx * lx + rdy * ly + rdz * lz;
        double sdot = sdot_raw > 0.0 ? sdot_raw : 0.0;
        double s2 = sdot * sdot;
        double s4 = s2 * s2;
        double s8 = s4 * s4;
        double s16 = s8 * s8;
        double s64 = s16 * s16 * s16 * s16;

        double skr = lerp_f64(0.42, 0.06, sky_t) + 0.58 * hz2 + 0.35 * s8 + 2.80 * s64;
        double skg = lerp_f64(0.32, 0.14, sky_t) + 0.30 * hz2 + 0.22 * s8 + 1.85 * s64;
        double skb = lerp_f64(0.36, 0.34, sky_t) + 0.12 * hz2 + 0.09 * s8 + 0.72 * s64;

        // 28-step progressive raymarch against heightfield
        double t = 0.65;
        double t_prev = 0.65;
        int hit = 0;
        for (int step = 0; step < 28; step++) {
            double px = rox + rdx * t;
            double py = roy + rdy * t;
            double pz = roz + rdz * t;
            double h = terrain_h(px, pz);
            double surf = h > water_y ? h : water_y;
            if (py <= surf) {
                hit = 1;
                break;
            }
            t_prev = t;
            double diff = py - surf;
            double dt = 0.22 + t * 0.055;
            if (diff > 0.18) {
                double cand = diff * 0.52;
                if (cand > dt) dt = cand;
            }
            if (dt > 1.85) dt = 1.85;
            t += dt;
            if (t > 28.0) break;
        }

        double cr = skr;
        double cg = skg;
        double cb = skb;

        if (hit == 1) {
            // 3 binary refinement steps
            double t_lo = t_prev;
            double t_hi = t;
            for (int r = 0; r < 3; r++) {
                double tm = 0.5 * (t_lo + t_hi);
                double mpx = rox + rdx * tm;
                double mpy = roy + rdy * tm;
                double mpz = roz + rdz * tm;
                double mh = terrain_h(mpx, mpz);
                double msurf = mh > water_y ? mh : water_y;
                if (mpy <= msurf) {
                    t_hi = tm;
                } else {
                    t_lo = tm;
                }
            }
            t = t_hi;
            double px = rox + rdx * t;
            double pz = roz + rdz * t;
            double h = terrain_h(px, pz);
            int is_water = (h <= water_y + 0.002) ? 1 : 0;
            double py = is_water ? water_y : h;

            double nx = 0.0;
            double ny = 1.0;
            double nz = 0.0;
            double ar = 0.0;
            double ag = 0.0;
            double ab = 0.0;
            double rough = 0.72;
            double metallic = 0.0;

            if (is_water == 1) {
                double eps_w = 0.04;
                double wx0 = water_ripple(px - eps_w, pz);
                double wx1 = water_ripple(px + eps_w, pz);
                double wz0 = water_ripple(px, pz - eps_w);
                double wz1 = water_ripple(px, pz + eps_w);
                double wnx = wx0 - wx1;
                double wny = 2.0 * eps_w;
                double wnz = wz0 - wz1;
                double inv_wn = 1.0 / sqrt(wnx * wnx + wny * wny + wnz * wnz);
                nx = wnx * inv_wn;
                ny = wny * inv_wn;
                nz = wnz * inv_wn;

                ar = 0.03;
                ag = 0.11;
                ab = 0.16;
                rough = 0.09;
                metallic = 0.02;
            } else {
                double eps = 0.018 + t * 0.0025;
                double hx0 = terrain_h(px - eps, pz);
                double hx1 = terrain_h(px + eps, pz);
                double hz0 = terrain_h(px, pz - eps);
                double hz1 = terrain_h(px, pz + eps);
                double gnx = hx0 - hx1;
                double gny = 2.0 * eps;
                double gnz = hz0 - hz1;
                double inv_gn = 1.0 / sqrt(gnx * gnx + gny * gny + gnz * gnz);
                nx = gnx * inv_gn;
                ny = gny * inv_gn;
                nz = gnz * inv_gn;

                // Material blend by altitude, slope, and sedimentary strata
                double strata = smooth_wave(py * 4.5 + value_noise(px * 0.9, pz * 0.9) * 0.7) * 0.5 + 0.5;
                double sand_k = 1.0 - smoothstep_f64(water_y + 0.02, water_y + 0.24, py);
                double cliff_k = smoothstep_f64(0.84, 0.56, ny);
                double snow_k = smoothstep_f64(1.95, 2.55, py) * smoothstep_f64(0.50, 0.80, ny);
                double moss_k = smoothstep_f64(0.76, 0.92, ny) * smoothstep_f64(water_y + 0.18, water_y + 0.55, py) * (1.0 - smoothstep_f64(1.35, 1.85, py));

                // Base terracotta / canyon sandstone
                ar = lerp_f64(0.36, 0.62, strata);
                ag = lerp_f64(0.18, 0.34, strata);
                ab = lerp_f64(0.12, 0.20, strata);
                rough = lerp_f64(0.82, 0.68, strata);

                // Subtle copper-gold mineral vein highlights on mid-upper bands
                double vein = smoothstep_f64(0.82, 0.96, strata) * (1.0 - cliff_k * 0.5);
                ar = lerp_f64(ar, 0.82, vein * 0.45);
                ag = lerp_f64(ag, 0.58, vein * 0.45);
                ab = lerp_f64(ab, 0.26, vein * 0.45);
                metallic = vein * 0.38;
                rough = lerp_f64(rough, 0.32, vein * 0.55);

                // Steep dark basalt cliff rock
                ar = lerp_f64(ar, 0.18, cliff_k * 0.72);
                ag = lerp_f64(ag, 0.15, cliff_k * 0.72);
                ab = lerp_f64(ab, 0.14, cliff_k * 0.72);
                rough = lerp_f64(rough, 0.88, cliff_k * 0.5);

                // Alpine sage/moss ledges
                ar = lerp_f64(ar, 0.16, moss_k * 0.65);
                ag = lerp_f64(ag, 0.27, moss_k * 0.65);
                ab = lerp_f64(ab, 0.12, moss_k * 0.65);

                // Wet river bank sand
                ar = lerp_f64(ar, 0.29, sand_k);
                ag = lerp_f64(ag, 0.23, sand_k);
                ab = lerp_f64(ab, 0.16, sand_k);
                rough = lerp_f64(rough, 0.45, sand_k);

                // High peak snow
                ar = lerp_f64(ar, 0.88, snow_k);
                ag = lerp_f64(ag, 0.90, snow_k);
                ab = lerp_f64(ab, 0.94, snow_k);
                rough = lerp_f64(rough, 0.42, snow_k);
                metallic = lerp_f64(metallic, 0.0, snow_k);
            }

            // 4-step soft canyon shadow march toward sun
            double shadow = 1.0;
            double st = 0.22;
            for (int s = 0; s < 4; s++) {
                double sx = px + lx * st;
                double sy = py + ly * st;
                double sz = pz + lz * st;
                double sh = terrain_h(sx, sz);
                double gap = sy - sh;
                if (gap < 0.01) {
                    shadow = 0.16;
                    break;
                }
                double cand = 2.6 * gap / st;
                if (cand < shadow) shadow = cand;
                st += 0.48 + (double)s * 0.35;
            }
            shadow = clamp_f64(shadow, 0.16, 1.0);

            // Cook-Torrance GGX PBR lighting
            double vx = -rdx;
            double vy = -rdy;
            double vz = -rdz;
            double hx_r = vx + lx;
            double hy_r = vy + ly;
            double hz_r = vz + lz;
            double inv_h = 1.0 / sqrt(hx_r * hx_r + hy_r * hy_r + hz_r * hz_r + 1e-12);
            double hx = hx_r * inv_h;
            double hy = hy_r * inv_h;
            double hz_v = hz_r * inv_h;

            double ndl_raw = nx * lx + ny * ly + nz * lz;
            double ndl = ndl_raw > 0.0 ? ndl_raw : 0.0;
            double ndv_raw = nx * vx + ny * vy + nz * vz;
            double ndv = ndv_raw > 0.001 ? ndv_raw : 0.001;
            double ndh_raw = nx * hx + ny * hy + nz * hz_v;
            double ndh = ndh_raw > 0.0 ? ndh_raw : 0.0;
            double hdv_raw = hx * vx + hy * vy + hz_v * vz;
            double hdv = clamp_f64(hdv_raw, 0.0, 1.0);

            double a = rough * rough;
            double a2 = a * a;
            double denom_d = ndh * ndh * (a2 - 1.0) + 1.0;
            double ndf = a2 / (pi * denom_d * denom_d + 1e-12);

            double k_g = (rough + 1.0) * (rough + 1.0) * 0.125;
            double g1v = ndv / (ndv * (1.0 - k_g) + k_g);
            double g1l = ndl / (ndl * (1.0 - k_g) + k_g);
            double geom = g1v * g1l;

            double f0r = lerp_f64(0.04, ar, metallic);
            double f0g = lerp_f64(0.04, ag, metallic);
            double f0b = lerp_f64(0.04, ab, metallic);
            double omh = 1.0 - hdv;
            double omh2 = omh * omh;
            double fres_k = omh2 * omh2 * omh;
            double fr = f0r + (1.0 - f0r) * fres_k;
            double fg = f0g + (1.0 - f0g) * fres_k;
            double fb = f0b + (1.0 - f0b) * fres_k;

            double spec_scale = (ndf * geom) / (4.0 * ndv * ndl + 0.001);
            double kdr = (1.0 - fr) * (1.0 - metallic) / pi;
            double kdg = (1.0 - fg) * (1.0 - metallic) / pi;
            double kdb = (1.0 - fb) * (1.0 - metallic) / pi;

            // Golden-hour sun radiance
            double sun_r = 4.10;
            double sun_g = 2.65;
            double sun_b = 1.45;

            double lr = (kdr * ar + fr * spec_scale) * sun_r * ndl * shadow;
            double lg = (kdg * ag + fg * spec_scale) * sun_g * ndl * shadow;
            double lb = (kdb * ab + fb * spec_scale) * sun_b * ndl * shadow;

            // Hemisphere ambient (sky dome + warm canyon bounce)
            double hemi = ny * 0.5 + 0.5;
            lr += ar * lerp_f64(0.16, 0.22, hemi);
            lg += ag * lerp_f64(0.10, 0.20, hemi);
            lb += ab * lerp_f64(0.08, 0.30, hemi);

            // Water Fresnel sky reflection
            if (is_water == 1) {
                double rdn = rdx * nx + rdy * ny + rdz * nz;
                double rfx = rdx - 2.0 * rdn * nx;
                double rfy = rdy - 2.0 * rdn * ny;
                double rfz = rdz - 2.0 * rdn * nz;
                double rt = clamp_f64(rfy * 1.1 + 0.08, 0.0, 1.0);
                double rhz = 1.0 - clamp_f64(abs_f64(rfy) * 3.8, 0.0, 1.0);
                double rsd_r = rfx * lx + rfy * ly + rfz * lz;
                double rsd = rsd_r > 0.0 ? rsd_r : 0.0;
                double rs2 = rsd * rsd;
                double rs4 = rs2 * rs2;
                double rs8 = rs4 * rs4;
                double rs16 = rs8 * rs8;
                double rs64 = rs16 * rs16 * rs16 * rs16;

                double ref_r = lerp_f64(0.42, 0.06, rt) + 0.58 * rhz * rhz + 2.6 * rs64;
                double ref_g = lerp_f64(0.32, 0.14, rt) + 0.30 * rhz * rhz + 1.7 * rs64;
                double ref_b = lerp_f64(0.36, 0.34, rt) + 0.12 * rhz * rhz + 0.65 * rs64;

                double omv = 1.0 - ndv;
                double omv2 = omv * omv;
                double w_fres = 0.06 + 0.88 * (omv2 * omv2 * omv);
                lr = lerp_f64(lr, ref_r, w_fres);
                lg = lerp_f64(lg, ref_g, w_fres);
                lb = lerp_f64(lb, ref_b, w_fres);
            }

            // Distance atmospheric fog
            double fog = 1.0 / (1.0 + t * t * 0.0042);
            double fog_r = lerp_f64(0.42, 0.58, sdot);
            double fog_g = lerp_f64(0.32, 0.40, sdot);
            double fog_b = lerp_f64(0.36, 0.28, sdot);
            cr = lerp_f64(fog_r, lr, fog);
            cg = lerp_f64(fog_g, lg, fog);
            cb = lerp_f64(fog_b, lb, fog);
        }

        double gr = aces_gamma(cr);
        double gg = aces_gamma(cg);
        double gb = aces_gamma(cb);

        int ri = (int)clamp_f64(gr * 255.0 + 0.5, 0.0, 255.0);
        int gi = (int)clamp_f64(gg * 255.0 + 0.5, 0.0, 255.0);
        int bi = (int)clamp_f64(gb * 255.0 + 0.5, 0.0, 255.0);

        int base = idx * 3;
        rgb[base] = (uint8_t)ri;
        rgb[base + 1] = (uint8_t)gi;
        rgb[base + 2] = (uint8_t)bi;
    }
}

int main(int argc, char **argv) {
    uint8_t *rgb = (uint8_t *)malloc(RGB_LEN);
    if (!rgb) return 1;

    render_pbr_terrain(rgb);

    if (argc >= 3 && strcmp(argv[1], "--ppm") == 0) {
        FILE *fp = fopen(argv[2], "wb");
        if (fp) {
            fprintf(fp, "P6\n%d %d\n255\n", WIDTH, HEIGHT);
            fwrite(rgb, 1, RGB_LEN, fp);
            fclose(fp);
        }
    }

    int64_t checksum = 0;
    for (int idx = 0; idx < N_PIXELS; idx++) {
        int base = idx * 3;
        int64_t r = (int64_t)rgb[base];
        int64_t g = (int64_t)rgb[base + 1];
        int64_t b = (int64_t)rgb[base + 2];
        int64_t w = (int64_t)(idx % 251) + 1;
        checksum += (r * 3 + g * 5 + b * 7) * w;
    }

    printf("%lld\n", (long long)checksum);
    free(rgb);
    return 0;
}
