#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define GRID_N 64
#define N_VERTS (GRID_N * GRID_N)
#define N_SUBSTEPS 120

static inline void accum_constraint(
    double x, double y, double z, double wa,
    const double *restrict px, const double *restrict py, const double *restrict pz,
    const double *restrict inv_m,
    size_t j, double rest, double alpha,
    double *sdx, double *sdy, double *sdz, double *cnt
) {
    double dx = x - px[j];
    double dy = y - py[j];
    double dz = z - pz[j];
    double dist = sqrt(dx * dx + dy * dy + dz * dz);
    if (dist > 0.000000001) {
        double ca = wa * (-(dist - rest) / (wa + inv_m[j] + alpha)) / dist;
        *sdx += ca * dx;
        *sdy += ca * dy;
        *sdz += ca * dz;
        *cnt += 1.0;
    }
}

static void xpbd_predict(
    double *restrict px, double *restrict py, double *restrict pz,
    double *restrict ox, double *restrict oy, double *restrict oz,
    double *restrict vx, double *restrict vy, double *restrict vz,
    const double *restrict inv_m,
    double dt,
    double w_t
) {
    for (size_t i = 0; i < N_VERTS; i++) {
        double cur_x = px[i];
        double cur_y = py[i];
        double cur_z = pz[i];
        ox[i] = cur_x;
        oy[i] = cur_y;
        oz[i] = cur_z;
        if (inv_m[i] > 0.0) {
            double fx = 0.65 * w_t + 0.15 * cur_y;
            double fy = -9.81;
            double fz = 2.4 + 1.1 * w_t + 0.25 * (cur_x - 0.5);
            double nvx = vx[i] + fx * dt;
            double nvy = vy[i] + fy * dt;
            double nvz = vz[i] + fz * dt;
            vx[i] = nvx;
            vy[i] = nvy;
            vz[i] = nvz;
            px[i] = cur_x + nvx * dt;
            py[i] = cur_y + nvy * dt;
            pz[i] = cur_z + nvz * dt;
        }
    }
}

static void solve_checkerboard_red(
    const double *restrict px, const double *restrict py, const double *restrict pz,
    double *restrict nx, double *restrict ny, double *restrict nz,
    const double *restrict inv_m,
    double spacing, double diag_rest, double bend_rest,
    double alpha_struct, double alpha_shear, double alpha_bend
) {
    for (size_t i = 0; i < N_VERTS; i++) {
        double x = px[i], y = py[i], z = pz[i];
        double wa = inv_m[i];
        size_t r = i / GRID_N;
        size_t c = i % GRID_N;
        if (wa > 0.0 && ((r + c) % 2) == 0) {
            double sdx = 0.0, sdy = 0.0, sdz = 0.0, cnt = 0.0;
            if (c > 0) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i - 1, spacing, alpha_struct, &sdx, &sdy, &sdz, &cnt);
            if (c < 63) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i + 1, spacing, alpha_struct, &sdx, &sdy, &sdz, &cnt);
            if (r > 0) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i - 64, spacing, alpha_struct, &sdx, &sdy, &sdz, &cnt);
            if (r < 63) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i + 64, spacing, alpha_struct, &sdx, &sdy, &sdz, &cnt);
            if (r > 0 && c > 0) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i - 65, diag_rest, alpha_shear, &sdx, &sdy, &sdz, &cnt);
            if (r > 0 && c < 63) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i - 63, diag_rest, alpha_shear, &sdx, &sdy, &sdz, &cnt);
            if (r < 63 && c > 0) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i + 63, diag_rest, alpha_shear, &sdx, &sdy, &sdz, &cnt);
            if (r < 63 && c < 63) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i + 65, diag_rest, alpha_shear, &sdx, &sdy, &sdz, &cnt);
            if (c > 1) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i - 2, bend_rest, alpha_bend, &sdx, &sdy, &sdz, &cnt);
            if (c < 62) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i + 2, bend_rest, alpha_bend, &sdx, &sdy, &sdz, &cnt);
            if (r > 1) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i - 128, bend_rest, alpha_bend, &sdx, &sdy, &sdz, &cnt);
            if (r < 62) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i + 128, bend_rest, alpha_bend, &sdx, &sdy, &sdz, &cnt);
            if (cnt > 0.0) {
                double inv_cnt = 1.0 / cnt;
                x += sdx * inv_cnt;
                y += sdy * inv_cnt;
                z += sdz * inv_cnt;
            }
        }
        nx[i] = x;
        ny[i] = y;
        nz[i] = z;
    }
}

static void solve_checkerboard_black_and_collide(
    const double *restrict nx, const double *restrict ny, const double *restrict nz,
    double *restrict px, double *restrict py, double *restrict pz,
    const double *restrict ox, const double *restrict oy, const double *restrict oz,
    double *restrict vx, double *restrict vy, double *restrict vz,
    const double *restrict inv_m,
    double spacing, double diag_rest, double bend_rest,
    double alpha_struct, double alpha_shear, double alpha_bend,
    double sx, double sy, double sz, double sr, double sr2,
    double inv_dt_damp
) {
    for (size_t i = 0; i < N_VERTS; i++) {
        double x = nx[i], y = ny[i], z = nz[i];
        double wa = inv_m[i];
        size_t r = i / GRID_N;
        size_t c = i % GRID_N;
        if (wa > 0.0) {
            if (((r + c) % 2) == 1) {
                double sdx = 0.0, sdy = 0.0, sdz = 0.0, cnt = 0.0;
                if (c > 0) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i - 1, spacing, alpha_struct, &sdx, &sdy, &sdz, &cnt);
                if (c < 63) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i + 1, spacing, alpha_struct, &sdx, &sdy, &sdz, &cnt);
                if (r > 0) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i - 64, spacing, alpha_struct, &sdx, &sdy, &sdz, &cnt);
                if (r < 63) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i + 64, spacing, alpha_struct, &sdx, &sdy, &sdz, &cnt);
                if (r > 0 && c > 0) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i - 65, diag_rest, alpha_shear, &sdx, &sdy, &sdz, &cnt);
                if (r > 0 && c < 63) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i - 63, diag_rest, alpha_shear, &sdx, &sdy, &sdz, &cnt);
                if (r < 63 && c > 0) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i + 63, diag_rest, alpha_shear, &sdx, &sdy, &sdz, &cnt);
                if (r < 63 && c < 63) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i + 65, diag_rest, alpha_shear, &sdx, &sdy, &sdz, &cnt);
                if (c > 1) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i - 2, bend_rest, alpha_bend, &sdx, &sdy, &sdz, &cnt);
                if (c < 62) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i + 2, bend_rest, alpha_bend, &sdx, &sdy, &sdz, &cnt);
                if (r > 1) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i - 128, bend_rest, alpha_bend, &sdx, &sdy, &sdz, &cnt);
                if (r < 62) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i + 128, bend_rest, alpha_bend, &sdx, &sdy, &sdz, &cnt);
                if (cnt > 0.0) {
                    double inv_cnt = 1.0 / cnt;
                    x += sdx * inv_cnt;
                    y += sdy * inv_cnt;
                    z += sdz * inv_cnt;
                }
            }
            double cdx = x - sx, cdy = y - sy, cdz = z - sz;
            double d2 = cdx * cdx + cdy * cdy + cdz * cdz;
            if (d2 < sr2 && d2 > 0.000000000001) {
                double scale = sr / sqrt(d2);
                x = sx + cdx * scale;
                y = sy + cdy * scale;
                z = sz + cdz * scale;
            }
            vx[i] = (x - ox[i]) * inv_dt_damp;
            vy[i] = (y - oy[i]) * inv_dt_damp;
            vz[i] = (z - oz[i]) * inv_dt_damp;
        }
        px[i] = x;
        py[i] = y;
        pz[i] = z;
    }
}

int main(void) {
    const double spacing = 0.05;
    const double diag_rest = spacing * sqrt(2.0);
    const double bend_rest = spacing * 2.0;
    const double dt = 0.004;
    const double inv_dt_damp = (1.0 / dt) * 0.996;
    const double alpha_struct = 0.000001 / (dt * dt);
    const double alpha_shear = 0.000004 / (dt * dt);
    const double alpha_bend = 0.000016 / (dt * dt);
    const double sx = 0.0, sy = 0.75, sz = 0.45, sr = 0.55, sr2 = sr * sr;

    double *px = (double *)malloc(N_VERTS * sizeof(double));
    double *py = (double *)malloc(N_VERTS * sizeof(double));
    double *pz = (double *)malloc(N_VERTS * sizeof(double));
    double *nx = (double *)malloc(N_VERTS * sizeof(double));
    double *ny = (double *)malloc(N_VERTS * sizeof(double));
    double *nz = (double *)malloc(N_VERTS * sizeof(double));
    double *ox = (double *)malloc(N_VERTS * sizeof(double));
    double *oy = (double *)malloc(N_VERTS * sizeof(double));
    double *oz = (double *)malloc(N_VERTS * sizeof(double));
    double *vx = (double *)malloc(N_VERTS * sizeof(double));
    double *vy = (double *)malloc(N_VERTS * sizeof(double));
    double *vz = (double *)malloc(N_VERTS * sizeof(double));
    double *inv_m = (double *)malloc(N_VERTS * sizeof(double));

    for (size_t row = 0; row < GRID_N; row++) {
        for (size_t col = 0; col < GRID_N; col++) {
            size_t i = row * GRID_N + col;
            double x0 = ((double)col - 31.5) * spacing;
            double y0 = 2.0 - (double)row * spacing;
            double z0 = 0.0;
            px[i] = nx[i] = ox[i] = x0;
            py[i] = ny[i] = oy[i] = y0;
            pz[i] = nz[i] = oz[i] = z0;
            vx[i] = vy[i] = vz[i] = 0.0;
            inv_m[i] = (row == 0 && (col == 0 || col == GRID_N - 1)) ? 0.0 : 1.0;
        }
    }

    for (size_t step = 0; step < N_SUBSTEPS; step++) {
        double phase_t = (double)(step % 40) * 0.05 - 1.0;
        double w_t = 1.0 - phase_t * phase_t;
        xpbd_predict(px, py, pz, ox, oy, oz, vx, vy, vz, inv_m, dt, w_t);
        solve_checkerboard_red(px, py, pz, nx, ny, nz, inv_m, spacing, diag_rest, bend_rest, alpha_struct, alpha_shear, alpha_bend);
        solve_checkerboard_black_and_collide(nx, ny, nz, px, py, pz, ox, oy, oz, vx, vy, vz, inv_m, spacing, diag_rest, bend_rest, alpha_struct, alpha_shear, alpha_bend, sx, sy, sz, sr, sr2, inv_dt_damp);
    }

    double sum = 0.0;
    for (size_t i = 0; i < N_VERTS; i++) {
        double w = 1.0 + (double)(i % 7) * 0.125;
        sum += (px[i] * 1.1 + py[i] * 1.3 + pz[i] * 1.7) * w;
    }
    printf("%lld\n", (long long)(sum * 1000.0));

    free(px); free(py); free(pz);
    free(nx); free(ny); free(nz);
    free(ox); free(oy); free(oz);
    free(vx); free(vy); free(vz);
    free(inv_m);
    return 0;
}
