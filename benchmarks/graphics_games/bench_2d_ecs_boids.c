#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define N_ENTITIES 8192
#define GRID_DIM 32
#define N_CELLS 1024
#define N_TICKS 60

static void build_grid(
    const double *restrict px,
    const double *restrict py,
    size_t *restrict cell_count,
    size_t *restrict cell_offset,
    size_t *restrict cell_cursor,
    size_t *restrict entity_cell,
    size_t *restrict sorted_ids
) {
    for (size_t c = 0; c < N_CELLS; c++) {
        cell_count[c] = 0;
    }

    for (size_t i = 0; i < N_ENTITIES; i++) {
        int64_t cx_i = (int64_t)(px[i] * 0.03125);
        if (cx_i < 0) cx_i = 0;
        if (cx_i > 31) cx_i = 31;
        int64_t cy_i = (int64_t)(py[i] * 0.03125);
        if (cy_i < 0) cy_i = 0;
        if (cy_i > 31) cy_i = 31;
        size_t cid = (size_t)(cy_i * 32 + cx_i);
        entity_cell[i] = cid;
        cell_count[cid]++;
    }

    size_t acc = 0;
    for (size_t c = 0; c < N_CELLS; c++) {
        cell_offset[c] = acc;
        cell_cursor[c] = acc;
        acc += cell_count[c];
    }
    cell_offset[N_CELLS] = acc;

    for (size_t i = 0; i < N_ENTITIES; i++) {
        size_t cid = entity_cell[i];
        size_t dst = cell_cursor[cid]++;
        sorted_ids[dst] = i;
    }
}

static void boids_step(
    const double *restrict px, const double *restrict py,
    const double *restrict vx, const double *restrict vy,
    double *restrict nx, double *restrict ny,
    double *restrict nvx, double *restrict nvy,
    const size_t *restrict cell_offset,
    const size_t *restrict sorted_ids
) {
    const double dt = 1.0 / 60.0;
    const double r_sep2 = 144.0;
    const double r_perc2 = 1024.0;
    const double max_speed = 140.0;
    const double min_speed = 20.0;
    const double max_speed2 = 19600.0;
    const double min_speed2 = 400.0;

    for (size_t i = 0; i < N_ENTITIES; i++) {
        double x = px[i];
        double y = py[i];
        double vx_i = vx[i];
        double vy_i = vy[i];

        int64_t cx_i = (int64_t)(x * 0.03125);
        if (cx_i < 0) cx_i = 0;
        if (cx_i > 31) cx_i = 31;
        int64_t cy_i = (int64_t)(y * 0.03125);
        if (cy_i < 0) cy_i = 0;
        if (cy_i > 31) cy_i = 31;

        double sep_x = 0.0, sep_y = 0.0, sep_cnt = 0.0;
        double ali_x = 0.0, ali_y = 0.0;
        double coh_x = 0.0, coh_y = 0.0;
        double cnt = 0.0;

        for (size_t dy_c = 0; dy_c < 3; dy_c++) {
            size_t ny_c = (size_t)((cy_i + (int64_t)dy_c + 31) % 32);
            size_t row_off = ny_c * GRID_DIM;
            for (size_t dx_c = 0; dx_c < 3; dx_c++) {
                size_t nx_c = (size_t)((cx_i + (int64_t)dx_c + 31) % 32);
                size_t nc = row_off + nx_c;
                size_t start = cell_offset[nc];
                size_t end = cell_offset[nc + 1];
                for (size_t k = start; k < end; k++) {
                    size_t j = sorted_ids[k];
                    if (j != i) {
                        double dx = px[j] - x;
                        double dy = py[j] - y;
                        if (dx > 512.0) {
                            dx -= 1024.0;
                        } else if (dx < -512.0) {
                            dx += 1024.0;
                        }
                        if (dy > 512.0) {
                            dy -= 1024.0;
                        } else if (dy < -512.0) {
                            dy += 1024.0;
                        }
                        double d2 = dx * dx + dy * dy;
                        if (d2 < r_perc2 && d2 > 0.0001) {
                            if (d2 < r_sep2) {
                                double inv_d2 = 1.0 / d2;
                                sep_x -= dx * inv_d2;
                                sep_y -= dy * inv_d2;
                                sep_cnt += 1.0;
                            }
                            ali_x += vx[j];
                            ali_y += vy[j];
                            coh_x += dx;
                            coh_y += dy;
                            cnt += 1.0;
                        }
                    }
                }
            }
        }

        double fx = 0.0, fy = 0.0;
        if (sep_cnt > 0.0) {
            double inv_s = 1.0 / sep_cnt;
            fx += sep_x * inv_s * 48.0;
            fy += sep_y * inv_s * 48.0;
        }
        if (cnt > 0.0) {
            double inv_c = 1.0 / cnt;
            fx += (ali_x * inv_c - vx_i) * 0.85;
            fy += (ali_y * inv_c - vy_i) * 0.85;
            fx += coh_x * inv_c * 0.45;
            fy += coh_y * inv_c * 0.45;
        }

        double nvx_i = vx_i + fx * dt;
        double nvy_i = vy_i + fy * dt;
        double sp2 = nvx_i * nvx_i + nvy_i * nvy_i;
        if (sp2 > max_speed2) {
            double scale = max_speed / sqrt(sp2);
            nvx_i *= scale;
            nvy_i *= scale;
        } else if (sp2 < min_speed2 && sp2 > 0.000001) {
            double scale = min_speed / sqrt(sp2);
            nvx_i *= scale;
            nvy_i *= scale;
        }

        double nx_i = x + nvx_i * dt;
        double ny_i = y + nvy_i * dt;
        if (nx_i >= 1024.0) {
            nx_i -= 1024.0;
        } else if (nx_i < 0.0) {
            nx_i += 1024.0;
        }
        if (ny_i >= 1024.0) {
            ny_i -= 1024.0;
        } else if (ny_i < 0.0) {
            ny_i += 1024.0;
        }

        nx[i] = nx_i;
        ny[i] = ny_i;
        nvx[i] = nvx_i;
        nvy[i] = nvy_i;
    }
}

int main(void) {
    double *px = (double *)malloc(N_ENTITIES * sizeof(double));
    double *py = (double *)malloc(N_ENTITIES * sizeof(double));
    double *vx = (double *)malloc(N_ENTITIES * sizeof(double));
    double *vy = (double *)malloc(N_ENTITIES * sizeof(double));
    double *nx = (double *)malloc(N_ENTITIES * sizeof(double));
    double *ny = (double *)malloc(N_ENTITIES * sizeof(double));
    double *nvx = (double *)malloc(N_ENTITIES * sizeof(double));
    double *nvy = (double *)malloc(N_ENTITIES * sizeof(double));

    size_t *cell_count = (size_t *)malloc(N_CELLS * sizeof(size_t));
    size_t *cell_offset = (size_t *)malloc((N_CELLS + 1) * sizeof(size_t));
    size_t *cell_cursor = (size_t *)malloc(N_CELLS * sizeof(size_t));
    size_t *entity_cell = (size_t *)malloc(N_ENTITIES * sizeof(size_t));
    size_t *sorted_ids = (size_t *)malloc(N_ENTITIES * sizeof(size_t));

    if (!px || !py || !vx || !vy || !nx || !ny || !nvx || !nvy ||
        !cell_count || !cell_offset || !cell_cursor || !entity_cell || !sorted_ids) {
        fprintf(stderr, "alloc failed\n");
        return 1;
    }

    int64_t s = 305419896;
    for (size_t i = 0; i < N_ENTITIES; i++) {
        s = (s * 1664525 + 1013904223) % 4294967296LL;
        double x0 = (double)(s % 1024000) * 0.001;
        s = (s * 1664525 + 1013904223) % 4294967296LL;
        double y0 = (double)(s % 1024000) * 0.001;
        s = (s * 1664525 + 1013904223) % 4294967296LL;
        double vx0 = (double)(s % 200000) * 0.001 - 100.0;
        s = (s * 1664525 + 1013904223) % 4294967296LL;
        double vy0 = (double)(s % 200000) * 0.001 - 100.0;
        px[i] = x0;
        py[i] = y0;
        vx[i] = vx0;
        vy[i] = vy0;
        nx[i] = x0;
        ny[i] = y0;
        nvx[i] = vx0;
        nvy[i] = vy0;
    }

    for (size_t step = 0; step < N_TICKS; step++) {
        if ((step % 2) == 0) {
            build_grid(px, py, cell_count, cell_offset, cell_cursor, entity_cell, sorted_ids);
            boids_step(px, py, vx, vy, nx, ny, nvx, nvy, cell_offset, sorted_ids);
        } else {
            build_grid(nx, ny, cell_count, cell_offset, cell_cursor, entity_cell, sorted_ids);
            boids_step(nx, ny, nvx, nvy, px, py, vx, vy, cell_offset, sorted_ids);
        }
    }

    double sum = 0.0;
    for (size_t i = 0; i < N_ENTITIES; i++) {
        double w = 1.0 + (double)(i % 13) * 0.0625;
        sum += (px[i] * 0.13 + py[i] * 0.17 + vx[i] * 0.23 + vy[i] * 0.29) * w;
    }
    printf("%lld\n", (long long)(sum * 100.0));

    free(px); free(py); free(vx); free(vy);
    free(nx); free(ny); free(nvx); free(nvy);
    free(cell_count); free(cell_offset); free(cell_cursor);
    free(entity_cell); free(sorted_ids);
    return 0;
}
