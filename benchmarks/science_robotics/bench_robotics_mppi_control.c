#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

int main(void) {
    const size_t rollouts = 4096;
    const size_t horizon = 64;
    const size_t ticks = 20;
    const double dt = 0.05;
    const double goal_x = 8.0, goal_y = 6.0;
    const double obs_x = 4.0, obs_y = 3.2, obs_r = 1.4;

    double *costs = (double *)malloc(rollouts * sizeof(double));
    double *u_steer = (double *)malloc(rollouts * sizeof(double));
    double *u_accel = (double *)malloc(rollouts * sizeof(double));

    int64_t total_chk = 0;
    double rob_x = 0.0, rob_y = 0.0, rob_v = 1.0, rob_th = 0.35;

    for (size_t t = 0; t < ticks; t++) {
        double rx0 = rob_x, ry0 = rob_y, rv0 = rob_v, rth0 = rob_th;
        double t_off = (double)t * 0.017;

        for (size_t k = 0; k < rollouts; k++) {
            double kf = (double)k * 0.000244140625;
            double steer_base = (kf - 0.5) * 1.4 + t_off * 0.1;
            double accel_base = (double)((k * 37 + t * 13) & 63) * 0.03125 - 1.0;

            double x = rx0, y = ry0, v = rv0, th = rth0, cost = 0.0;
            for (size_t h = 0; h < horizon; h++) {
                double hf = (double)h * 0.015625;
                double w = steer_base * (1.0 - 0.3 * hf);
                double a = accel_base * (1.0 - 0.2 * hf);

                double th2 = th * th;
                double sth = th * (1.0 - th2 * (0.16666666666666666 - th2 * 0.008333333333333333));
                double cth = 1.0 - th2 * (0.5 - th2 * 0.041666666666666664);

                x += v * cth * dt;
                y += v * sth * dt;
                v += a * dt;
                if (v < 0.2) v = 0.2;
                else if (v > 4.5) v = 4.5;
                th += w * dt;
                if (th > 1.5) th = 1.5;
                else if (th < -1.5) th = -1.5;

                double gx = goal_x - x, gy = goal_y - y;
                double gdist = sqrt(gx * gx + gy * gy + 0.0001);
                double ox = x - obs_x, oy = y - obs_y;
                double odist = sqrt(ox * ox + oy * oy + 0.0001);
                double pen = odist < obs_r ? (obs_r - odist) * 25.0 : 0.0;

                cost += gdist * 0.4 + pen + w * w * 0.15 + a * a * 0.08;
            }
            costs[k] = cost;
            u_steer[k] = steer_base;
            u_accel[k] = accel_base;
        }

        size_t best_k = 0;
        double best_c = costs[0];
        for (size_t k = 1; k < rollouts; k++) {
            if (costs[k] < best_c) {
                best_c = costs[k];
                best_k = k;
            }
        }
        double bw = u_steer[best_k], ba = u_accel[best_k];
        double th2 = rob_th * rob_th;
        double sth = rob_th * (1.0 - th2 * (0.16666666666666666 - th2 * 0.008333333333333333));
        double cth = 1.0 - th2 * (0.5 - th2 * 0.041666666666666664);
        rob_x += rob_v * cth * dt;
        rob_y += rob_v * sth * dt;
        rob_v += ba * dt;
        if (rob_v < 0.2) rob_v = 0.2; else if (rob_v > 4.5) rob_v = 4.5;
        rob_th += bw * dt;
        if (rob_th > 1.5) rob_th = 1.5; else if (rob_th < -1.5) rob_th = -1.5;

        total_chk += (int64_t)(best_c * 100.0) + (int64_t)best_k;
    }
    printf("%lld\n", (long long)total_chk);
    free(costs); free(u_steer); free(u_accel);
    return 0;
}
