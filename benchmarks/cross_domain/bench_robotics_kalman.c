#include <stdio.h>
#include <stdint.h>

static int64_t run_kalman_pid(size_t steps) {
    double x_est = 0.0, p_err = 1.0, q = 0.001, r = 0.05;
    double integral = 0.0, prev_err = 0.0, dt = 0.001;
    double kp = 2.4, ki = 0.35, kd = 0.08, target = 10.0, acc = 0.0;
    for (size_t i = 0; i < steps; i++) {
        if ((i % 10000) == 0) target = (target > 5.0) ? 2.0 : 10.0;
        double noise = (double)((i * 1103515245ULL + 12345ULL) % 1024ULL) * 0.0002 - 0.1;
        double z = x_est + (target - x_est) * 0.02 + noise;
        double p_pred = p_err + q;
        double k_gain = p_pred / (p_pred + r);
        x_est = x_est + k_gain * (z - x_est);
        p_err = (1.0 - k_gain) * p_pred;
        double err = target - x_est;
        integral = integral + err * dt;
        double deriv = (err - prev_err) / dt;
        double u = kp * err + ki * integral + kd * deriv;
        prev_err = err;
        x_est = x_est + u * dt * 0.1;
        acc = acc + u * 0.000001;
    }
    return (int64_t)(acc * 1000.0);
}

int main(void) {
    printf("%lld\n", (long long)run_kalman_pid(10000000));
    return 0;
}
