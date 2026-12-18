#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static constexpr size_t N_ENTITIES = 8192;
static constexpr size_t GRID_DIM = 32;
static constexpr size_t N_CELLS = 1024;
static constexpr size_t N_TICKS = 60;

static void build_grid(
    const double* __restrict px,
    const double* __restrict py,
    size_t* __restrict cell_count,
    size_t* __restrict cell_offset,
    size_t* __restrict cell_cursor,
    size_t* __restrict entity_cell,
    size_t* __restrict sorted_ids
) {
    for (size_t c = 0; c < N_CELLS; ++c) {
        cell_count[c] = 0;
    }

    for (size_t i = 0; i < N_ENTITIES; ++i) {
        int64_t cx_i = static_cast<int64_t>(px[i] * 0.03125);
        if (cx_i < 0) cx_i = 0;
        if (cx_i > 31) cx_i = 31;
        int64_t cy_i = static_cast<int64_t>(py[i] * 0.03125);
        if (cy_i < 0) cy_i = 0;
        if (cy_i > 31) cy_i = 31;
        size_t cid = static_cast<size_t>(cy_i * 32 + cx_i);
        entity_cell[i] = cid;
        ++cell_count[cid];
    }

    size_t acc = 0;
    for (size_t c = 0; c < N_CELLS; ++c) {
        cell_offset[c] = acc;
        cell_cursor[c] = acc;
        acc += cell_count[c];
    }
    cell_offset[N_CELLS] = acc;

    for (size_t i = 0; i < N_ENTITIES; ++i) {
        size_t cid = entity_cell[i];
        size_t dst = cell_cursor[cid]++;
        sorted_ids[dst] = i;
    }
}

static void boids_step(
    const double* __restrict px, const double* __restrict py,
    const double* __restrict vx, const double* __restrict vy,
    double* __restrict nx, double* __restrict ny,
    double* __restrict nvx, double* __restrict nvy,
    const size_t* __restrict cell_offset,
    const size_t* __restrict sorted_ids
) {
    constexpr double dt = 1.0 / 60.0;
    constexpr double r_sep2 = 144.0;
    constexpr double r_perc2 = 1024.0;
    constexpr double max_speed = 140.0;
    constexpr double min_speed = 20.0;
    constexpr double max_speed2 = 19600.0;
    constexpr double min_speed2 = 400.0;

    for (size_t i = 0; i < N_ENTITIES; ++i) {
        double x = px[i];
        double y = py[i];
        double vx_i = vx[i];
        double vy_i = vy[i];

        int64_t cx_i = static_cast<int64_t>(x * 0.03125);
        if (cx_i < 0) cx_i = 0;
        if (cx_i > 31) cx_i = 31;
        int64_t cy_i = static_cast<int64_t>(y * 0.03125);
        if (cy_i < 0) cy_i = 0;
        if (cy_i > 31) cy_i = 31;

        double sep_x = 0.0, sep_y = 0.0, sep_cnt = 0.0;
        double ali_x = 0.0, ali_y = 0.0;
        double coh_x = 0.0, coh_y = 0.0;
        double cnt = 0.0;

        for (size_t dy_c = 0; dy_c < 3; ++dy_c) {
            size_t ny_c = static_cast<size_t>((cy_i + static_cast<int64_t>(dy_c) + 31) % 32);
            size_t row_off = ny_c * GRID_DIM;
            for (size_t dx_c = 0; dx_c < 3; ++dx_c) {
                size_t nx_c = static_cast<size_t>((cx_i + static_cast<int64_t>(dx_c) + 31) % 32);
                size_t nc = row_off + nx_c;
                size_t start = cell_offset[nc];
                size_t end = cell_offset[nc + 1];
                for (size_t k = start; k < end; ++k) {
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
            double scale = max_speed / std::sqrt(sp2);
            nvx_i *= scale;
            nvy_i *= scale;
        } else if (sp2 < min_speed2 && sp2 > 0.000001) {
            double scale = min_speed / std::sqrt(sp2);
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

int main() {
    std::vector<double> px(N_ENTITIES), py(N_ENTITIES), vx(N_ENTITIES), vy(N_ENTITIES);
    std::vector<double> nx(N_ENTITIES), ny(N_ENTITIES), nvx(N_ENTITIES), nvy(N_ENTITIES);
    std::vector<size_t> cell_count(N_CELLS), cell_offset(N_CELLS + 1), cell_cursor(N_CELLS);
    std::vector<size_t> entity_cell(N_ENTITIES), sorted_ids(N_ENTITIES);

    int64_t s = 305419896;
    for (size_t i = 0; i < N_ENTITIES; ++i) {
        s = (s * 1664525LL + 1013904223LL) % 4294967296LL;
        double x0 = static_cast<double>(s % 1024000) * 0.001;
        s = (s * 1664525LL + 1013904223LL) % 4294967296LL;
        double y0 = static_cast<double>(s % 1024000) * 0.001;
        s = (s * 1664525LL + 1013904223LL) % 4294967296LL;
        double vx0 = static_cast<double>(s % 200000) * 0.001 - 100.0;
        s = (s * 1664525LL + 1013904223LL) % 4294967296LL;
        double vy0 = static_cast<double>(s % 200000) * 0.001 - 100.0;
        px[i] = nx[i] = x0;
        py[i] = ny[i] = y0;
        vx[i] = nvx[i] = vx0;
        vy[i] = nvy[i] = vy0;
    }

    for (size_t step = 0; step < N_TICKS; ++step) {
        if ((step % 2) == 0) {
            build_grid(px.data(), py.data(), cell_count.data(), cell_offset.data(), cell_cursor.data(), entity_cell.data(), sorted_ids.data());
            boids_step(px.data(), py.data(), vx.data(), vy.data(), nx.data(), ny.data(), nvx.data(), nvy.data(), cell_offset.data(), sorted_ids.data());
        } else {
            build_grid(nx.data(), ny.data(), cell_count.data(), cell_offset.data(), cell_cursor.data(), entity_cell.data(), sorted_ids.data());
            boids_step(nx.data(), ny.data(), nvx.data(), nvy.data(), px.data(), py.data(), vx.data(), vy.data(), cell_offset.data(), sorted_ids.data());
        }
    }

    double sum = 0.0;
    for (size_t i = 0; i < N_ENTITIES; ++i) {
        double w = 1.0 + static_cast<double>(i % 13) * 0.0625;
        sum += (px[i] * 0.13 + py[i] * 0.17 + vx[i] * 0.23 + vy[i] * 0.29) * w;
    }
    std::printf("%lld\n", static_cast<long long>(sum * 100.0));
    return 0;
}
