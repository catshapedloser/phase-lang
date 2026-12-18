#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static inline double fast_sin(double x) {
    const double two_pi = 6.283185307179586;
    const double pi = 3.141592653589793;
    int64_t k = (int64_t)(x / two_pi);
    double r = x - (double)k * two_pi;
    if (r > pi) r -= two_pi;
    else if (r < -pi) r += two_pi;
    double r2 = r * r;
    return r * (1.0 - r2 * (0.16666666666666666 - r2 * (0.008333333333333333 - r2 * 0.0001984126984126984)));
}

static inline double fast_cos(double x) {
    return fast_sin(x + 1.5707963267948966);
}

static inline int64_t map_wall(int64_t mx, int64_t my) {
    if (mx <= 0 || my <= 0 || mx >= 23 || my >= 23) return 1;
    if ((mx == 6 || mx == 17) && (my >= 4 && my <= 19) && (my != 11 && my != 12)) return 2;
    if ((my == 6 || my == 17) && (mx >= 9 && mx <= 14) && (mx != 11)) return 3;
    if ((mx % 5 == 0) && (my % 5 == 0)) return 4;
    return 0;
}

int main(void) {
    const size_t width = 1280, height = 720, total_px = width * height, frames = 60;
    int64_t * restrict draw_starts = (int64_t *)malloc(width * sizeof(int64_t));
    int64_t * restrict draw_ends = (int64_t *)malloc(width * sizeof(int64_t));
    uint32_t * restrict wall_colors = (uint32_t *)malloc(width * sizeof(uint32_t));
    uint32_t * restrict fb = (uint32_t *)malloc(total_px * sizeof(uint32_t));
    if (!draw_starts || !draw_ends || !wall_colors || !fb) return 1;
    int64_t total_chk = 0;

    for (size_t f = 0; f < frames; ++f) {
        double angle = (double)f * 0.052;
        double dir_x = fast_cos(angle), dir_y = fast_sin(angle);
        double plane_x = -dir_y * 0.66, plane_y = dir_x * 0.66;
        double pos_x = 11.5, pos_y = 11.5;

        for (size_t col = 0; col < width; ++col) {
            double cam_x = 2.0 * (double)col / (double)width - 1.0;
            double ray_x = dir_x + plane_x * cam_x;
            double ray_y = dir_y + plane_y * cam_x;
            int64_t map_x = 11, map_y = 11;

            double abs_rx = ray_x < 0.0 ? -ray_x : ray_x;
            double abs_ry = ray_y < 0.0 ? -ray_y : ray_y;
            double delta_x = abs_rx < 1e-9 ? 1e9 : 1.0 / abs_rx;
            double delta_y = abs_ry < 1e-9 ? 1e9 : 1.0 / abs_ry;

            int64_t step_x = 1;
            double side_x = ((double)map_x + 1.0 - pos_x) * delta_x;
            if (ray_x < 0.0) { step_x = -1; side_x = (pos_x - (double)map_x) * delta_x; }

            int64_t step_y = 1;
            double side_y = ((double)map_y + 1.0 - pos_y) * delta_y;
            if (ray_y < 0.0) { step_y = -1; side_y = (pos_y - (double)map_y) * delta_y; }

            int64_t hit = 0, side = 0, steps = 0;
            while (hit == 0 && steps < 64) {
                if (side_x < side_y) { side_x += delta_x; map_x += step_x; side = 0; }
                else { side_y += delta_y; map_y += step_y; side = 1; }
                hit = map_wall(map_x, map_y);
                steps++;
            }

            double perp = side == 0 ? (side_x - delta_x) : (side_y - delta_y);
            if (perp < 0.05) perp = 0.05;
            int64_t line_h = (int64_t)((double)height / perp);
            int64_t ds = -(line_h / 2) + (int64_t)height / 2;
            if (ds < 0) ds = 0;
            int64_t de = (line_h / 2) + (int64_t)height / 2;
            if (de >= (int64_t)height) de = (int64_t)height - 1;

            int64_t r_c = 180, g_c = 50, b_c = 45;
            if (hit == 2) { r_c = 50; g_c = 160; b_c = 80; }
            else if (hit == 3) { r_c = 60; g_c = 100; b_c = 200; }
            else if (hit == 4) { r_c = 210; g_c = 175; b_c = 60; }
            if (side == 1) { r_c /= 2; g_c /= 2; b_c /= 2; }

            draw_starts[col] = ds;
            draw_ends[col] = de;
            wall_colors[col] = (uint32_t)((r_c * 65536) + (g_c * 256) + b_c);
        }

        for (size_t y = 0; y < height; ++y) {
            int64_t yi = (int64_t)y;
            uint32_t floor_col = (uint32_t)(((30 + ((yi - 360) / 8)) * 65536) + ((26 + ((yi - 360) / 8)) * 256) + (22 + ((yi - 360) / 8)));
            uint32_t *row = fb + y * width;
            for (size_t col = 0; col < width; ++col) {
                if (yi < draw_starts[col]) row[col] = 1580072u;
                else if (yi <= draw_ends[col]) row[col] = wall_colors[col];
                else row[col] = floor_col;
            }
        }

        for (size_t p = 0; p < total_px; p += 997) total_chk += (int64_t)(fb[p] & 255u);
    }
    printf("%lld\n", (long long)total_chk);
    free(fb); free(wall_colors); free(draw_ends); free(draw_starts);
    return 0;
}
