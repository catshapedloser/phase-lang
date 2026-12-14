#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

struct Car {
  double vx, vy, yaw, r_yaw, score;
};

static inline double pacejka_lat(double slip, double fz, double mu) {
  const double b = 10.5, c = 1.65, e = -0.35;
  double ba = b * slip;
  double phi = ba - e * (ba - std::atan(ba));
  return mu * fz * std::sin(c * std::atan(phi));
}

int main() {
  const int n_cars = 1000, n_steps = 10;
  std::vector<Car> cars(n_cars);
  for (int c = 0; c < n_cars; ++c) {
    cars[c] = {32.0 + (c % 7), 4.5, 0.25, 0.42, 0.0};
  }
  const double mu_grip = 1.05, camber_rad = 12.0 * 0.01745329, boost_pwr = 1.58, dt = 0.016;
  auto t0 = std::chrono::high_resolution_clock::now();
  for (int st = 0; st < n_steps; ++st) {
    for (int c = 0; c < n_cars; ++c) {
      double v_tot = std::sqrt(cars[c].vx * cars[c].vx + cars[c].vy * cars[c].vy + 0.1);
      double slip_f = std::atan(cars[c].vy / (std::abs(cars[c].vx) + 1.0)) - 0.35;
      double slip_r = std::atan((cars[c].vy - 1.35 * cars[c].r_yaw) / (std::abs(cars[c].vx) + 1.0));
      double fy_f = pacejka_lat(slip_f, 6500.0, mu_grip);
      double fy_r = pacejka_lat(slip_r, 6800.0, mu_grip * 0.92);
      double ax = 12.0 * boost_pwr - 0.002 * v_tot * v_tot;
      double ay = (fy_f + fy_r) / 1320.0 + 9.81 * std::sin(camber_rad);
      cars[c].vx += (ax + cars[c].vy * cars[c].r_yaw) * dt;
      cars[c].vy += (ay - cars[c].vx * cars[c].r_yaw) * dt;
      cars[c].r_yaw += ((fy_f * 1.3 - fy_r * 1.35) / 2100.0) * dt;
      cars[c].yaw += cars[c].r_yaw * dt;
      cars[c].score += std::abs(slip_r) * v_tot * dt * 120.0;
    }
  }
  auto t1 = std::chrono::high_resolution_clock::now();
  double p_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  double sum_sc = 0.0;
  for (auto& car : cars) sum_sc += car.score;

  const int rw = 1280, rh = 720;
  std::vector<uint8_t> rgb(rw * rh * 3, 0);
  auto tr0 = std::chrono::high_resolution_clock::now();
  for (int py = 0; py < rh; ++py) {
    for (int px = 0; px < rw; ++px) {
      double fx = (px - 640.0) / 640.0;
      int idx = (py * rw + px) * 3;
      if (py < 300) {
        double t = py / 300.0;
        rgb[idx] = (uint8_t)std::min(255.0, 28.0 + 190.0 * t);
        rgb[idx + 1] = (uint8_t)std::min(255.0, 16.0 + 75.0 * t);
        rgb[idx + 2] = (uint8_t)std::min(255.0, 64.0 + 70.0 * (1.0 - t));
      } else {
        double depth = 1.0 / ((py - 299) / 420.0 + 0.04);
        double curve = 0.35 * std::sin(depth * 0.22);
        double dx_road = std::abs(fx - curve) * (1.0 + depth * 0.12);
        if (dx_road < 0.62) {
          bool stripe = ((int)(depth * 1.4)) % 2 == 0;
          double base_c = stripe ? 44.0 : 36.0;
          double edge_glow = dx_road > 0.56 ? 1.0 : 0.0;
          rgb[idx] = (uint8_t)std::min(255.0, base_c + edge_glow * 210.0);
          rgb[idx + 1] = (uint8_t)std::min(255.0, base_c + edge_glow * 80.0);
          rgb[idx + 2] = (uint8_t)std::min(255.0, base_c + 12.0 + edge_glow * 180.0);
        } else {
          rgb[idx] = 18; rgb[idx + 1] = 24; rgb[idx + 2] = 36;
        }
      }
    }
  }
  auto tr1 = std::chrono::high_resolution_clock::now();
  double r_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();
  uint64_t fnv = 14695981039346656037ULL;
  for (uint8_t b : rgb) { fnv ^= b; fnv *= 1099511628211ULL; }
  std::cout << "[C++ -O3] physics_ms=" << p_ms << " mean_score=" << (sum_sc / n_cars)
            << " render_ms=" << r_ms << " render_fps=" << (1000.0 / (r_ms + 0.001))
            << " fnv1a=" << fnv << "\n";
  return 0;
}
