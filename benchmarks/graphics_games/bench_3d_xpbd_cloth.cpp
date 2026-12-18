#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

constexpr std::size_t GRID_N = 64;
constexpr std::size_t N_VERTS = GRID_N * GRID_N;
constexpr std::size_t N_SUBSTEPS = 120;

static inline void accum_constraint(
    double x, double y, double z, double wa,
    const double *__restrict px, const double *__restrict py, const double *__restrict pz,
    const double *__restrict inv_m,
    std::size_t j, double rest, double alpha,
    double &sdx, double &sdy, double &sdz, double &cnt
) {
    double dx = x - px[j];
    double dy = y - py[j];
    double dz = z - pz[j];
    double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (dist > 0.000000001) {
        double ca = wa * (-(dist - rest) / (wa + inv_m[j] + alpha)) / dist;
        sdx += ca * dx;
        sdy += ca * dy;
        sdz += ca * dz;
        cnt += 1.0;
    }
}

static void xpbd_predict(
    double *__restrict px, double *__restrict py, double *__restrict pz,
    double *__restrict ox, double *__restrict oy, double *__restrict oz,
    double *__restrict vx, double *__restrict vy, double *__restrict vz,
    const double *__restrict inv_m,
    double dt,
    double w_t
) {
    for (std::size_t i = 0; i < N_VERTS; ++i) {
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
    const double *__restrict px, const double *__restrict py, const double *__restrict pz,
    double *__restrict nx, double *__restrict ny, double *__restrict nz,
    const double *__restrict inv_m,
    double spacing, double diag_rest, double bend_rest,
    double alpha_struct, double alpha_shear, double alpha_bend
) {
    for (std::size_t i = 0; i < N_VERTS; ++i) {
        double x = px[i], y = py[i], z = pz[i];
        double wa = inv_m[i];
        std::size_t r = i / GRID_N;
        std::size_t c = i % GRID_N;
        if (wa > 0.0 && ((r + c) % 2) == 0) {
            double sdx = 0.0, sdy = 0.0, sdz = 0.0, cnt = 0.0;
            if (c > 0) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i - 1, spacing, alpha_struct, sdx, sdy, sdz, cnt);
            if (c < 63) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i + 1, spacing, alpha_struct, sdx, sdy, sdz, cnt);
            if (r > 0) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i - 64, spacing, alpha_struct, sdx, sdy, sdz, cnt);
            if (r < 63) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i + 64, spacing, alpha_struct, sdx, sdy, sdz, cnt);
            if (r > 0 && c > 0) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i - 65, diag_rest, alpha_shear, sdx, sdy, sdz, cnt);
            if (r > 0 && c < 63) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i - 63, diag_rest, alpha_shear, sdx, sdy, sdz, cnt);
            if (r < 63 && c > 0) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i + 63, diag_rest, alpha_shear, sdx, sdy, sdz, cnt);
            if (r < 63 && c < 63) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i + 65, diag_rest, alpha_shear, sdx, sdy, sdz, cnt);
            if (c > 1) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i - 2, bend_rest, alpha_bend, sdx, sdy, sdz, cnt);
            if (c < 62) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i + 2, bend_rest, alpha_bend, sdx, sdy, sdz, cnt);
            if (r > 1) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i - 128, bend_rest, alpha_bend, sdx, sdy, sdz, cnt);
            if (r < 62) accum_constraint(x, y, z, wa, px, py, pz, inv_m, i + 128, bend_rest, alpha_bend, sdx, sdy, sdz, cnt);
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
    const double *__restrict nx, const double *__restrict ny, const double *__restrict nz,
    double *__restrict px, double *__restrict py, double *__restrict pz,
    const double *__restrict ox, const double *__restrict oy, const double *__restrict oz,
    double *__restrict vx, double *__restrict vy, double *__restrict vz,
    const double *__restrict inv_m,
    double spacing, double diag_rest, double bend_rest,
    double alpha_struct, double alpha_shear, double alpha_bend,
    double sx, double sy, double sz, double sr, double sr2,
    double inv_dt_damp
) {
    for (std::size_t i = 0; i < N_VERTS; ++i) {
        double x = nx[i], y = ny[i], z = nz[i];
        double wa = inv_m[i];
        std::size_t r = i / GRID_N;
        std::size_t c = i % GRID_N;
        if (wa > 0.0) {
            if (((r + c) % 2) == 1) {
                double sdx = 0.0, sdy = 0.0, sdz = 0.0, cnt = 0.0;
                if (c > 0) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i - 1, spacing, alpha_struct, sdx, sdy, sdz, cnt);
                if (c < 63) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i + 1, spacing, alpha_struct, sdx, sdy, sdz, cnt);
                if (r > 0) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i - 64, spacing, alpha_struct, sdx, sdy, sdz, cnt);
                if (r < 63) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i + 64, spacing, alpha_struct, sdx, sdy, sdz, cnt);
                if (r > 0 && c > 0) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i - 65, diag_rest, alpha_shear, sdx, sdy, sdz, cnt);
                if (r > 0 && c < 63) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i - 63, diag_rest, alpha_shear, sdx, sdy, sdz, cnt);
                if (r < 63 && c > 0) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i + 63, diag_rest, alpha_shear, sdx, sdy, sdz, cnt);
                if (r < 63 && c < 63) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i + 65, diag_rest, alpha_shear, sdx, sdy, sdz, cnt);
                if (c > 1) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i - 2, bend_rest, alpha_bend, sdx, sdy, sdz, cnt);
                if (c < 62) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i + 2, bend_rest, alpha_bend, sdx, sdy, sdz, cnt);
                if (r > 1) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i - 128, bend_rest, alpha_bend, sdx, sdy, sdz, cnt);
                if (r < 62) accum_constraint(x, y, z, wa, nx, ny, nz, inv_m, i + 128, bend_rest, alpha_bend, sdx, sdy, sdz, cnt);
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
                double scale = sr / std::sqrt(d2);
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

int main() {
    const double spacing = 0.05;
    const double diag_rest = spacing * std::sqrt(2.0);
    const double bend_rest = spacing * 2.0;
    const double dt = 0.004;
    const double inv_dt_damp = (1.0 / dt) * 0.996;
    const double alpha_struct = 0.000001 / (dt * dt);
    const double alpha_shear = 0.000004 / (dt * dt);
    const double alpha_bend = 0.000016 / (dt * dt);
    const double sx = 0.0, sy = 0.75, sz = 0.45, sr = 0.55, sr2 = sr * sr;

    std::vector<double> px(N_VERTS), py(N_VERTS), pz(N_VERTS);
    std::vector<double> nx(N_VERTS), ny(N_VERTS), nz(N_VERTS);
    std::vector<double> ox(N_VERTS), oy(N_VERTS), oz(N_VERTS);
    std::vector<double> vx(N_VERTS, 0.0), vy(N_VERTS, 0.0), vz(N_VERTS, 0.0);
    std::vector<double> inv_m(N_VERTS, 1.0);

    for (std::size_t row = 0; row < GRID_N; ++row) {
        for (std::size_t col = 0; col < GRID_N; ++col) {
            std::size_t i = row * GRID_N + col;
            double x0 = (static_cast<double>(col) - 31.5) * spacing;
            double y0 = 2.0 - static_cast<double>(row) * spacing;
            double z0 = 0.0;
            px[i] = nx[i] = ox[i] = x0;
            py[i] = ny[i] = oy[i] = y0;
            pz[i] = nz[i] = oz[i] = z0;
            if (row == 0 && (col == 0 || col == GRID_N - 1)) {
                inv_m[i] = 0.0;
            }
        }
    }

    for (std::size_t step = 0; step < N_SUBSTEPS; ++step) {
        double phase_t = static_cast<double>(step % 40) * 0.05 - 1.0;
        double w_t = 1.0 - phase_t * phase_t;
        xpbd_predict(px.data(), py.data(), pz.data(), ox.data(), oy.data(), oz.data(), vx.data(), vy.data(), vz.data(), inv_m.data(), dt, w_t);
        solve_checkerboard_red(px.data(), py.data(), pz.data(), nx.data(), ny.data(), nz.data(), inv_m.data(), spacing, diag_rest, bend_rest, alpha_struct, alpha_shear, alpha_bend);
        solve_checkerboard_black_and_collide(nx.data(), ny.data(), nz.data(), px.data(), py.data(), pz.data(), ox.data(), oy.data(), oz.data(), vx.data(), vy.data(), vz.data(), inv_m.data(), spacing, diag_rest, bend_rest, alpha_struct, alpha_shear, alpha_bend, sx, sy, sz, sr, sr2, inv_dt_damp);
    }

    double sum = 0.0;
    for (std::size_t i = 0; i < N_VERTS; ++i) {
        double w = 1.0 + static_cast<double>(i % 7) * 0.125;
        sum += (px[i] * 1.1 + py[i] * 1.3 + pz[i] * 1.7) * w;
    }
    std::cout << static_cast<long long>(sum * 1000.0) << "\n";
    return 0;
}
