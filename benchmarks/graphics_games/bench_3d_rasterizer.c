#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define W 640
#define H 360
#define N_PIX (W * H)
#define N_TRIS 3728

static const double PI = 3.14159265358979323846;
static const double TWO_PI = 6.28318530717958647692;

static inline double clamp_f64(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline double aces_gamma(double x) {
    double cx = x > 0.0 ? x : 0.0;
    double num = cx * (2.51 * cx + 0.03);
    double den = cx * (2.43 * cx + 0.59) + 0.14;
    double mapped = clamp_f64(num / den, 0.0, 1.0);
    return sqrt(mapped);
}

static inline double min3(double a, double b, double c) {
    double m = a < b ? a : b;
    return m < c ? m : c;
}

static inline double max3(double a, double b, double c) {
    double m = a > b ? a : b;
    return m > c ? m : c;
}

static void torus_pos(double u, double v, double *ox, double *oy, double *oz) {
    double cu = cos(u), su = sin(u);
    double cv = cos(v), sv = sin(v);
    double rm = 0.26 * (1.0 + 0.13 * cos(6.0 * u) * cos(3.0 * v));
    double rad = 0.96 + rm * cv;
    double px = rad * cu;
    double py = rm * sv;
    double pz = rad * su;
    double cx = cos(0.55), sx = sin(0.55);
    double y1 = py * cx - pz * sx;
    double z1 = py * sx + pz * cx;
    double cy = cos(-0.35), sy = sin(-0.35);
    *ox = px * cy + z1 * sy;
    *oy = y1 + 1.42;
    *oz = -px * sy + z1 * cy;
}

static void build_scene(
    double *v0x, double *v0y, double *v0z,
    double *v1x, double *v1y, double *v1z,
    double *v2x, double *v2y, double *v2z,
    int64_t *mat_id
) {
    int idx = 0;
    // 1. Torus: 48 x 24 x 2 = 2304
    for (int i = 0; i < 48; i++) {
        double u0 = TWO_PI * ((double)i / 48.0);
        double u1 = TWO_PI * ((double)(i + 1) / 48.0);
        for (int j = 0; j < 24; j++) {
            double v0 = TWO_PI * ((double)j / 24.0);
            double v1 = TWO_PI * ((double)(j + 1) / 24.0);
            double p00x, p00y, p00z, p10x, p10y, p10z;
            double p11x, p11y, p11z, p01x, p01y, p01z;
            torus_pos(u0, v0, &p00x, &p00y, &p00z);
            torus_pos(u1, v0, &p10x, &p10y, &p10z);
            torus_pos(u1, v1, &p11x, &p11y, &p11z);
            torus_pos(u0, v1, &p01x, &p01y, &p01z);

            v0x[idx] = p00x; v0y[idx] = p00y; v0z[idx] = p00z;
            v1x[idx] = p01x; v1y[idx] = p01y; v1z[idx] = p01z;
            v2x[idx] = p11x; v2y[idx] = p11y; v2z[idx] = p11z;
            mat_id[idx++] = 2;

            v0x[idx] = p00x; v0y[idx] = p00y; v0z[idx] = p00z;
            v1x[idx] = p11x; v1y[idx] = p11y; v1z[idx] = p11z;
            v2x[idx] = p10x; v2y[idx] = p10y; v2z[idx] = p10z;
            mat_id[idx++] = 2;
        }
    }

    // 2. Center core sphere: 20 x 10 x 2 = 400
    for (int i = 0; i < 20; i++) {
        double u0 = TWO_PI * ((double)i / 20.0);
        double u1 = TWO_PI * ((double)(i + 1) / 20.0);
        double cu0 = cos(u0), su0 = sin(u0), cu1 = cos(u1), su1 = sin(u1);
        for (int j = 0; j < 10; j++) {
            double v0 = PI * ((double)j / 10.0);
            double v1 = PI * ((double)(j + 1) / 10.0);
            double sv0 = sin(v0), cv0 = cos(v0), sv1 = sin(v1), cv1 = cos(v1);

            double p00x = 0.43 * sv0 * cu0, p00y = 1.42 + 0.43 * cv0, p00z = 0.43 * sv0 * su0;
            double p10x = 0.43 * sv0 * cu1, p10y = 1.42 + 0.43 * cv0, p10z = 0.43 * sv0 * su1;
            double p11x = 0.43 * sv1 * cu1, p11y = 1.42 + 0.43 * cv1, p11z = 0.43 * sv1 * su1;
            double p01x = 0.43 * sv1 * cu0, p01y = 1.42 + 0.43 * cv1, p01z = 0.43 * sv1 * su0;

            v0x[idx] = p00x; v0y[idx] = p00y; v0z[idx] = p00z;
            v1x[idx] = p10x; v1y[idx] = p10y; v1z[idx] = p10z;
            v2x[idx] = p11x; v2y[idx] = p11y; v2z[idx] = p11z;
            mat_id[idx++] = 3;

            v0x[idx] = p00x; v0y[idx] = p00y; v0z[idx] = p00z;
            v1x[idx] = p11x; v1y[idx] = p11y; v1z[idx] = p11z;
            v2x[idx] = p01x; v2y[idx] = p01y; v2z[idx] = p01z;
            mat_id[idx++] = 3;
        }
    }

    // 3. Left cyan crystal moon: 16 x 8 x 2 = 256
    for (int i = 0; i < 16; i++) {
        double u0 = TWO_PI * ((double)i / 16.0);
        double u1 = TWO_PI * ((double)(i + 1) / 16.0);
        double cu0 = cos(u0), su0 = sin(u0), cu1 = cos(u1), su1 = sin(u1);
        for (int j = 0; j < 8; j++) {
            double v0 = PI * ((double)j / 8.0);
            double v1 = PI * ((double)(j + 1) / 8.0);
            double sv0 = sin(v0), cv0 = cos(v0), sv1 = sin(v1), cv1 = cos(v1);

            double p00x = -1.78 + 0.28 * sv0 * cu0, p00y = 0.92 + 0.39 * cv0, p00z = 0.72 + 0.28 * sv0 * su0;
            double p10x = -1.78 + 0.28 * sv0 * cu1, p10y = 0.92 + 0.39 * cv0, p10z = 0.72 + 0.28 * sv0 * su1;
            double p11x = -1.78 + 0.28 * sv1 * cu1, p11y = 0.92 + 0.39 * cv1, p11z = 0.72 + 0.28 * sv1 * su1;
            double p01x = -1.78 + 0.28 * sv1 * cu0, p01y = 0.92 + 0.39 * cv1, p01z = 0.72 + 0.28 * sv1 * su0;

            v0x[idx] = p00x; v0y[idx] = p00y; v0z[idx] = p00z;
            v1x[idx] = p10x; v1y[idx] = p10y; v1z[idx] = p10z;
            v2x[idx] = p11x; v2y[idx] = p11y; v2z[idx] = p11z;
            mat_id[idx++] = 3;

            v0x[idx] = p00x; v0y[idx] = p00y; v0z[idx] = p00z;
            v1x[idx] = p11x; v1y[idx] = p11y; v1z[idx] = p11z;
            v2x[idx] = p01x; v2y[idx] = p01y; v2z[idx] = p01z;
            mat_id[idx++] = 3;
        }
    }

    // 4. Right magenta crystal moon: 16 x 8 x 2 = 256
    for (int i = 0; i < 16; i++) {
        double u0 = TWO_PI * ((double)i / 16.0);
        double u1 = TWO_PI * ((double)(i + 1) / 16.0);
        double cu0 = cos(u0), su0 = sin(u0), cu1 = cos(u1), su1 = sin(u1);
        for (int j = 0; j < 8; j++) {
            double v0 = PI * ((double)j / 8.0);
            double v1 = PI * ((double)(j + 1) / 8.0);
            double sv0 = sin(v0), cv0 = cos(v0), sv1 = sin(v1), cv1 = cos(v1);

            double p00x = 1.82 + 0.26 * sv0 * cu0, p00y = 0.86 + 0.37 * cv0, p00z = 0.58 + 0.26 * sv0 * su0;
            double p10x = 1.82 + 0.26 * sv0 * cu1, p10y = 0.86 + 0.37 * cv0, p10z = 0.58 + 0.26 * sv0 * su1;
            double p11x = 1.82 + 0.26 * sv1 * cu1, p11y = 0.86 + 0.37 * cv1, p11z = 0.58 + 0.26 * sv1 * su1;
            double p01x = 1.82 + 0.26 * sv1 * cu0, p01y = 0.86 + 0.37 * cv1, p01z = 0.58 + 0.26 * sv1 * su0;

            v0x[idx] = p00x; v0y[idx] = p00y; v0z[idx] = p00z;
            v1x[idx] = p10x; v1y[idx] = p10y; v1z[idx] = p10z;
            v2x[idx] = p11x; v2y[idx] = p11y; v2z[idx] = p11z;
            mat_id[idx++] = 4;

            v0x[idx] = p00x; v0y[idx] = p00y; v0z[idx] = p00z;
            v1x[idx] = p11x; v1y[idx] = p11y; v1z[idx] = p11z;
            v2x[idx] = p01x; v2y[idx] = p01y; v2z[idx] = p01z;
            mat_id[idx++] = 4;
        }
    }

    // 5. Perspective ground grid: 16 x 16 x 2 = 512
    double span = 28.8;
    double half = 14.4;
    double step = span / 16.0;
    for (int i = 0; i < 16; i++) {
        double x0 = -half + (double)i * step;
        double x1 = x0 + step;
        for (int j = 0; j < 16; j++) {
            double z0 = -half + (double)j * step;
            double z1 = z0 + step;
            int64_t m = ((i + j) % 2 == 0) ? 0 : 1;

            v0x[idx] = x0; v0y[idx] = 0.0; v0z[idx] = z0;
            v1x[idx] = x0; v1y[idx] = 0.0; v1z[idx] = z1;
            v2x[idx] = x1; v2y[idx] = 0.0; v2z[idx] = z1;
            mat_id[idx++] = m;

            v0x[idx] = x0; v0y[idx] = 0.0; v0z[idx] = z0;
            v1x[idx] = x1; v1y[idx] = 0.0; v1z[idx] = z1;
            v2x[idx] = x1; v2y[idx] = 0.0; v2z[idx] = z0;
            mat_id[idx++] = m;
        }
    }
}

int main(void) {
    double *v0x = (double *)malloc(N_TRIS * sizeof(double));
    double *v0y = (double *)malloc(N_TRIS * sizeof(double));
    double *v0z = (double *)malloc(N_TRIS * sizeof(double));
    double *v1x = (double *)malloc(N_TRIS * sizeof(double));
    double *v1y = (double *)malloc(N_TRIS * sizeof(double));
    double *v1z = (double *)malloc(N_TRIS * sizeof(double));
    double *v2x = (double *)malloc(N_TRIS * sizeof(double));
    double *v2y = (double *)malloc(N_TRIS * sizeof(double));
    double *v2z = (double *)malloc(N_TRIS * sizeof(double));
    int64_t *mat_id = (int64_t *)malloc(N_TRIS * sizeof(int64_t));

    double *s0x = (double *)malloc(N_TRIS * sizeof(double));
    double *s0y = (double *)malloc(N_TRIS * sizeof(double));
    double *iw0 = (double *)malloc(N_TRIS * sizeof(double));
    double *s1x = (double *)malloc(N_TRIS * sizeof(double));
    double *s1y = (double *)malloc(N_TRIS * sizeof(double));
    double *iw1 = (double *)malloc(N_TRIS * sizeof(double));
    double *s2x = (double *)malloc(N_TRIS * sizeof(double));
    double *s2y = (double *)malloc(N_TRIS * sizeof(double));
    double *iw2 = (double *)malloc(N_TRIS * sizeof(double));
    double *fnx = (double *)malloc(N_TRIS * sizeof(double));
    double *fny = (double *)malloc(N_TRIS * sizeof(double));
    double *fnz = (double *)malloc(N_TRIS * sizeof(double));
    double *inv_area = (double *)malloc(N_TRIS * sizeof(double));
    int64_t *t_min_x = (int64_t *)malloc(N_TRIS * sizeof(int64_t));
    int64_t *t_max_x = (int64_t *)malloc(N_TRIS * sizeof(int64_t));
    int64_t *t_min_y = (int64_t *)malloc(N_TRIS * sizeof(int64_t));
    int64_t *t_max_y = (int64_t *)malloc(N_TRIS * sizeof(int64_t));
    int64_t *t_valid = (int64_t *)malloc(N_TRIS * sizeof(int64_t));
    double *p0xw = (double *)malloc(N_TRIS * sizeof(double));
    double *p0yw = (double *)malloc(N_TRIS * sizeof(double));
    double *p0zw = (double *)malloc(N_TRIS * sizeof(double));
    double *p1xw = (double *)malloc(N_TRIS * sizeof(double));
    double *p1yw = (double *)malloc(N_TRIS * sizeof(double));
    double *p1zw = (double *)malloc(N_TRIS * sizeof(double));
    double *p2xw = (double *)malloc(N_TRIS * sizeof(double));
    double *p2yw = (double *)malloc(N_TRIS * sizeof(double));
    double *p2zw = (double *)malloc(N_TRIS * sizeof(double));

    double *skr_buf = (double *)malloc(N_PIX * sizeof(double));
    double *skg_buf = (double *)malloc(N_PIX * sizeof(double));
    double *skb_buf = (double *)malloc(N_PIX * sizeof(double));
    double *zbuf = (double *)malloc(N_PIX * sizeof(double));
    uint8_t *fb_r = (uint8_t *)malloc(N_PIX);
    uint8_t *fb_g = (uint8_t *)malloc(N_PIX);
    uint8_t *fb_b = (uint8_t *)malloc(N_PIX);

    build_scene(v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, mat_id);

    const double cam_x = 0.0, cam_y = 2.55, cam_z = 5.85;
    double fx = -cam_x, fy = 1.15 - cam_y, fz = -cam_z;
    double inv_f = 1.0 / sqrt(fx * fx + fy * fy + fz * fz);
    double fwx = fx * inv_f, fwy = fy * inv_f, fwz = fz * inv_f;
    double inv_r = 1.0 / sqrt(fwz * fwz + fwx * fwx);
    double rx = -fwz * inv_r, ry = 0.0, rz = fwx * inv_r;
    double ux = ry * fwz - rz * fwy;
    double uy = rz * fwx - rx * fwz;
    double uz = rx * fwy - ry * fwx;

    const double width = 640.0, height = 360.0;
    const double aspect = width / height;
    const double focal = 1.90;
    const double proj_x = focal / aspect, proj_y = focal;

    double inv_l = 1.0 / sqrt(0.56 * 0.56 + 0.72 * 0.72 + 0.42 * 0.42);
    double lx = 0.56 * inv_l, ly = 0.72 * inv_l, lz = 0.42 * inv_l;

    // Stage 1: MVP transform & backface culling
    for (int t = 0; t < N_TRIS; t++) {
        double x0 = v0x[t], y0 = v0y[t], z0 = v0z[t];
        double x1 = v1x[t], y1 = v1y[t], z1 = v1z[t];
        double x2 = v2x[t], y2 = v2y[t], z2 = v2z[t];

        double dx0 = x0 - cam_x, dy0 = y0 - cam_y, dz0 = z0 - cam_z;
        double vx0 = dx0 * rx + dy0 * ry + dz0 * rz;
        double vy0 = dx0 * ux + dy0 * uy + dz0 * uz;
        double vz0 = dx0 * fwx + dy0 * fwy + dz0 * fwz;

        double dx1 = x1 - cam_x, dy1 = y1 - cam_y, dz1 = z1 - cam_z;
        double vx1 = dx1 * rx + dy1 * ry + dz1 * rz;
        double vy1 = dx1 * ux + dy1 * uy + dz1 * uz;
        double vz1 = dx1 * fwx + dy1 * fwy + dz1 * fwz;

        double dx2 = x2 - cam_x, dy2 = y2 - cam_y, dz2 = z2 - cam_z;
        double vx2 = dx2 * rx + dy2 * ry + dz2 * rz;
        double vy2 = dx2 * ux + dy2 * uy + dz2 * uz;
        double vz2 = dx2 * fwx + dy2 * fwy + dz2 * fwz;

        t_valid[t] = 0;
        if (vz0 > 0.25 && vz1 > 0.25 && vz2 > 0.25) {
            double w0i = 1.0 / vz0, w1i = 1.0 / vz1, w2i = 1.0 / vz2;
            double px0 = (vx0 * proj_x * w0i * 0.5 + 0.5) * width;
            double py0 = (0.5 - vy0 * proj_y * w0i * 0.5) * height;
            double px1 = (vx1 * proj_x * w1i * 0.5 + 0.5) * width;
            double py1 = (0.5 - vy1 * proj_y * w1i * 0.5) * height;
            double px2 = (vx2 * proj_x * w2i * 0.5 + 0.5) * width;
            double py2 = (0.5 - vy2 * proj_y * w2i * 0.5) * height;

            double ar = (px1 - px0) * (py2 - py0) - (py1 - py0) * (px2 - px0);
            if (ar < -1e-6) {
                int64_t mn_x = (int64_t)floor(min3(px0, px1, px2));
                int64_t mx_x = (int64_t)ceil(max3(px0, px1, px2));
                int64_t mn_y = (int64_t)floor(min3(py0, py1, py2));
                int64_t mx_y = (int64_t)ceil(max3(py0, py1, py2));
                if (mx_x >= 0 && mn_x < W && mx_y >= 0 && mn_y < H) {
                    if (mn_x < 0) mn_x = 0;
                    if (mx_x >= W) mx_x = W - 1;
                    if (mn_y < 0) mn_y = 0;
                    if (mx_y >= H) mx_y = H - 1;

                    double e1x = x1 - x0, e1y = y1 - y0, e1z = z1 - z0;
                    double e2x = x2 - x0, e2y = y2 - y0, e2z = z2 - z0;
                    double nx_r = e1y * e2z - e1z * e2y;
                    double ny_r = e1z * e2x - e1x * e2z;
                    double nz_r = e1x * e2y - e1y * e2x;
                    double fn_l = sqrt(nx_r * nx_r + ny_r * ny_r + nz_r * nz_r);
                    double inv_fn = fn_l > 1e-12 ? 1.0 / fn_l : 1.0 / 1e-12;

                    s0x[t] = px0; s0y[t] = py0; iw0[t] = w0i;
                    s1x[t] = px1; s1y[t] = py1; iw1[t] = w1i;
                    s2x[t] = px2; s2y[t] = py2; iw2[t] = w2i;
                    fnx[t] = nx_r * inv_fn; fny[t] = ny_r * inv_fn; fnz[t] = nz_r * inv_fn;
                    inv_area[t] = 1.0 / ar;
                    t_min_x[t] = mn_x; t_max_x[t] = mx_x;
                    t_min_y[t] = mn_y; t_max_y[t] = mx_y;
                    p0xw[t] = x0 * w0i; p0yw[t] = y0 * w0i; p0zw[t] = z0 * w0i;
                    p1xw[t] = x1 * w1i; p1yw[t] = y1 * w1i; p1zw[t] = z1 * w1i;
                    p2xw[t] = x2 * w2i; p2yw[t] = y2 * w2i; p2zw[t] = z2 * w2i;
                    t_valid[t] = 1;
                }
            }
        }
    }

    // Stage 2a: Sky background fill & Z-buffer clear
    for (int y = 0; y < H; y++) {
        double ndc_y = 1.0 - 2.0 * (((double)y + 0.5) / height);
        double gy = ndc_y / proj_y;
        int row = y * W;
        for (int x = 0; x < W; x++) {
            double ndc_x = 2.0 * (((double)x + 0.5) / width) - 1.0;
            double gx = ndc_x / proj_x;
            double rdx_r = gx * rx + gy * ux + fwx;
            double rdy_r = gx * ry + gy * uy + fwy;
            double rdz_r = gx * rz + gy * uz + fwz;
            double inv_rd = 1.0 / sqrt(rdx_r * rdx_r + rdy_r * rdy_r + rdz_r * rdz_r);
            double rdx = rdx_r * inv_rd, rdy = rdy_r * inv_rd, rdz = rdz_r * inv_rd;

            double t_sky = clamp_f64(rdy * 0.85 + 0.15, 0.0, 1.0);
            double hz = 1.0 - clamp_f64(fabs(rdy) * 4.5, 0.0, 1.0);
            double hz2 = hz * hz;
            double sd_r = rdx * lx + rdy * ly + rdz * lz;
            double sd = sd_r > 0.0 ? sd_r : 0.0;
            double s2 = sd * sd, s4 = s2 * s2, s8 = s4 * s4;
            double s16 = s8 * s8, s32 = s16 * s16, s64 = s32 * s32;
            double sun_k = s8 * 0.18 + s64 * 1.6;

            double skr = 0.045 * (1.0 - t_sky) + 0.008 * t_sky + 0.14 * hz2 + 0.85 * sun_k;
            double skg = 0.028 * (1.0 - t_sky) + 0.014 * t_sky + 0.055 * hz2 + 0.52 * sun_k;
            double skb = 0.095 * (1.0 - t_sky) + 0.055 * t_sky + 0.13 * hz2 + 0.30 * sun_k;

            int pidx = row + x;
            skr_buf[pidx] = skr; skg_buf[pidx] = skg; skb_buf[pidx] = skb;
            zbuf[pidx] = 1e9;
            fb_r[pidx] = (uint8_t)(aces_gamma(skr) * 255.0);
            fb_g[pidx] = (uint8_t)(aces_gamma(skg) * 255.0);
            fb_b[pidx] = (uint8_t)(aces_gamma(skb) * 255.0);
        }
    }

    // Stage 2b: Perspective-correct triangle rasterization
    for (int t = 0; t < N_TRIS; t++) {
        if (!t_valid[t]) continue;
        int64_t py0 = t_min_y[t], py1 = t_max_y[t];
        int64_t px0 = t_min_x[t], px1 = t_max_x[t];
        double x0 = s0x[t], y0 = s0y[t], x1 = s1x[t], y1 = s1y[t], x2 = s2x[t], y2 = s2y[t];
        double inv_a = inv_area[t];
        double w0i = iw0[t], w1i = iw1[t], w2i = iw2[t];
        double nx = fnx[t], ny = fny[t], nz = fnz[t];
        double x0w = p0xw[t], y0w = p0yw[t], z0w = p0zw[t];
        double x1w = p1xw[t], y1w = p1yw[t], z1w = p1zw[t];
        double x2w = p2xw[t], y2w = p2yw[t], z2w = p2zw[t];
        int64_t m = mat_id[t];

        double al_r = 0.018, al_g = 0.022, al_b = 0.042;
        double er = 0.0, eg = 0.0, eb = 0.0;
        double spec_k = 0.22, rim_k = 0.08;
        if (m == 1) { al_r = 0.14; al_g = 0.15; al_b = 0.20; spec_k = 0.30; rim_k = 0.10; }
        else if (m == 2) { al_r = 0.78; al_g = 0.42; al_b = 0.14; spec_k = 1.90; rim_k = 0.55; }
        else if (m == 3) { al_r = 0.06; al_g = 0.72; al_b = 0.92; er = 0.06; eg = 0.58; eb = 0.85; spec_k = 1.55; rim_k = 0.95; }
        else if (m == 4) { al_r = 0.88; al_g = 0.12; al_b = 0.42; er = 0.78; eg = 0.09; eb = 0.36; spec_k = 1.55; rim_k = 0.95; }

        double ndotl_r = nx * lx + ny * ly + nz * lz;
        double ndotl = ndotl_r > 0.0 ? ndotl_r : 0.0;
        double sky_amb = 0.5 + 0.5 * ny;
        double dx21 = x2 - x1, dy21 = y2 - y1;
        double dx02 = x0 - x2, dy02 = y0 - y2;
        double dx10 = x1 - x0, dy10 = y1 - y0;

        for (int64_t y = py0; y <= py1; y++) {
            double py_f = (double)y + 0.5;
            double base0 = dx21 * (py_f - y1);
            double base1 = dx02 * (py_f - y2);
            double base2 = dx10 * (py_f - y0);
            int row = (int)y * W;
            for (int64_t x = px0; x <= px1; x++) {
                double px_f = (double)x + 0.5;
                double w0 = base0 - dy21 * (px_f - x1);
                double w1 = base1 - dy02 * (px_f - x2);
                double w2 = base2 - dy10 * (px_f - x0);
                if (w0 <= 0.0 && w1 <= 0.0 && w2 <= 0.0) {
                    double b0 = w0 * inv_a, b1 = w1 * inv_a, b2 = w2 * inv_a;
                    double inv_w = b0 * w0i + b1 * w1i + b2 * w2i;
                    double z_view = 1.0 / inv_w;
                    int pidx = row + (int)x;
                    if (z_view < zbuf[pidx]) {
                        zbuf[pidx] = z_view;
                        double wx = (b0 * x0w + b1 * x1w + b2 * x2w) * z_view;
                        double wy = (b0 * y0w + b1 * y1w + b2 * y2w) * z_view;
                        double wz = (b0 * z0w + b1 * z1w + b2 * z2w) * z_view;

                        double vvx_r = cam_x - wx, vvy_r = cam_y - wy, vvz_r = cam_z - wz;
                        double inv_v = 1.0 / sqrt(vvx_r * vvx_r + vvy_r * vvy_r + vvz_r * vvz_r);
                        double vvx = vvx_r * inv_v, vvy = vvy_r * inv_v, vvz = vvz_r * inv_v;

                        double hx = lx + vvx, hy = ly + vvy, hz_v = lz + vvz;
                        double inv_h = 1.0 / sqrt(hx * hx + hy * hy + hz_v * hz_v);
                        double nh_r = (nx * hx + ny * hy + nz * hz_v) * inv_h;
                        double nh = nh_r > 0.0 ? nh_r : 0.0;
                        double sp2 = nh * nh, sp4 = sp2 * sp2, sp8 = sp4 * sp4;
                        double sp16 = sp8 * sp8, sp32 = sp16 * sp16;

                        double ndotv = clamp_f64(nx * vvx + ny * vvy + nz * vvz, 0.0, 1.0);
                        double f1 = 1.0 - ndotv;
                        double f2 = f1 * f1;
                        double fresnel = f2 * f2 * f1;

                        double p1x = -1.78 - wx, p1y = 0.92 - wy, p1z = 0.72 - wz;
                        double d1_sq = p1x * p1x + p1y * p1y + p1z * p1z;
                        double inv_p1 = 1.0 / sqrt(d1_sq + 0.0001);
                        double nl1_r = (nx * p1x + ny * p1y + nz * p1z) * inv_p1;
                        double att1 = (nl1_r > 0.0 ? nl1_r : 0.0) / (0.28 + d1_sq * 0.72);

                        double p2x = 1.82 - wx, p2y = 0.86 - wy, p2z = 0.58 - wz;
                        double d2_sq = p2x * p2x + p2y * p2y + p2z * p2z;
                        double inv_p2 = 1.0 / sqrt(d2_sq + 0.0001);
                        double nl2_r = (nx * p2x + ny * p2y + nz * p2z) * inv_p2;
                        double att2 = (nl2_r > 0.0 ? nl2_r : 0.0) / (0.28 + d2_sq * 0.72);

                        double lr = al_r * (ndotl * 1.15 + sky_amb * 0.12 + att1 * 0.18 + att2 * 2.15) + sp32 * spec_k * 1.45 + er + rim_k * 0.42 * fresnel;
                        double lg = al_g * (ndotl * 1.02 + sky_amb * 0.14 + att1 * 1.65 + att2 * 0.25) + sp32 * spec_k * 1.15 + eg + rim_k * 0.68 * fresnel;
                        double lb = al_b * (ndotl * 0.88 + sky_amb * 0.22 + att1 * 2.15 + att2 * 0.72) + sp32 * spec_k * 0.88 + eb + rim_k * 1.05 * fresnel;

                        if (m == 0 || m == 1) {
                            double fx_g = fabs(wx / 1.8 - floor(wx / 1.8 + 0.5));
                            double fz_g = fabs(wz / 1.8 - floor(wz / 1.8 + 0.5));
                            if (fx_g < 0.022 || fz_g < 0.022) {
                                lr += 0.025; lg += 0.055; lb += 0.11;
                            }
                        }

                        double fog = 1.0 / (1.0 + z_view * z_view * 0.0085);
                        double cr = lr * fog + skr_buf[pidx] * (1.0 - fog);
                        double cg = lg * fog + skg_buf[pidx] * (1.0 - fog);
                        double cb = lb * fog + skb_buf[pidx] * (1.0 - fog);

                        fb_r[pidx] = (uint8_t)(aces_gamma(cr) * 255.0);
                        fb_g[pidx] = (uint8_t)(aces_gamma(cg) * 255.0);
                        fb_b[pidx] = (uint8_t)(aces_gamma(cb) * 255.0);
                    }
                }
            }
        }
    }

    int64_t checksum = 0;
    for (int i = 0; i < N_PIX; i++) {
        int64_t w = (int64_t)(i % 7) + 1;
        checksum += ((int64_t)fb_r[i] * 3 + (int64_t)fb_g[i] * 5 + (int64_t)fb_b[i] * 7) * w;
    }
    printf("%lld\n", (long long)checksum);

    free(v0x); free(v0y); free(v0z); free(v1x); free(v1y); free(v1z);
    free(v2x); free(v2y); free(v2z); free(mat_id);
    free(s0x); free(s0y); free(iw0); free(s1x); free(s1y); free(iw1);
    free(s2x); free(s2y); free(iw2); free(fnx); free(fny); free(fnz);
    free(inv_area); free(t_min_x); free(t_max_x); free(t_min_y); free(t_max_y); free(t_valid);
    free(p0xw); free(p0yw); free(p0zw); free(p1xw); free(p1yw); free(p1zw);
    free(p2xw); free(p2yw); free(p2zw);
    free(skr_buf); free(skg_buf); free(skb_buf); free(zbuf);
    free(fb_r); free(fb_g); free(fb_b);
    return 0;
}
