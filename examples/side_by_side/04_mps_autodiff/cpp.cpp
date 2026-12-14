#include <cstddef>
#include <span>
#include <vector>

double mps_bond_energy(std::span<const double> a, std::span<const double> b,
                       std::span<const double> h, std::size_t chi) {
    std::vector<double> psi(chi * 4 * chi, 0.0);
    for (std::size_t l = 0; l < chi; ++l) {
        for (std::size_t p = 0; p < 2; ++p) {
            for (std::size_t q = 0; q < 2; ++q) {
                for (std::size_t r = 0; r < chi; ++r) {
                    double sum = 0.0;
                    for (std::size_t m = 0; m < chi; ++m) {
                        sum += a[(l * 2 + p) * chi + m] * b[(m * 2 + q) * chi + r];
                    }
                    psi[((l * chi + r) * 4) + (p * 2 + q)] = sum;
                }
            }
        }
    }
    double energy = 0.0;
    for (std::size_t lr_idx = 0; lr_idx < chi * chi; ++lr_idx) {
        const std::size_t base = lr_idx * 4;
        for (std::size_t s1 = 0; s1 < 4; ++s1) {
            double h_row = 0.0;
            for (std::size_t s2 = 0; s2 < 4; ++s2) {
                h_row += h[s1 * 4 + s2] * psi[base + s2];
            }
            energy += psi[base + s1] * h_row;
        }
    }
    return energy;
}

double mps_gd_step(std::span<double> a, std::span<const double> b,
                   std::span<const double> h, std::size_t chi, double lr) {
    std::vector<double> psi(chi * 4 * chi, 0.0);
    for (std::size_t l = 0; l < chi; ++l) {
        for (std::size_t p = 0; p < 2; ++p) {
            for (std::size_t q = 0; q < 2; ++q) {
                for (std::size_t r = 0; r < chi; ++r) {
                    double sum = 0.0;
                    for (std::size_t m = 0; m < chi; ++m) {
                        sum += a[(l * 2 + p) * chi + m] * b[(m * 2 + q) * chi + r];
                    }
                    psi[((l * chi + r) * 4) + (p * 2 + q)] = sum;
                }
            }
        }
    }
    std::vector<double> dpsi(chi * 4 * chi, 0.0);
    double energy = 0.0;
    for (std::size_t lr_idx = 0; lr_idx < chi * chi; ++lr_idx) {
        const std::size_t base = lr_idx * 4;
        for (std::size_t s1 = 0; s1 < 4; ++s1) {
            double row = 0.0;
            for (std::size_t s2 = 0; s2 < 4; ++s2) {
                row += (h[s1 * 4 + s2] + h[s2 * 4 + s1]) * psi[base + s2];
            }
            dpsi[base + s1] = row;
            energy += 0.5 * psi[base + s1] * row;
        }
    }
    for (std::size_t l = 0; l < chi; ++l) {
        for (std::size_t p = 0; p < 2; ++p) {
            for (std::size_t m = 0; m < chi; ++m) {
                double acc = 0.0;
                for (std::size_t q = 0; q < 2; ++q) {
                    for (std::size_t r = 0; r < chi; ++r) {
                        acc += dpsi[((l * chi + r) * 4) + (p * 2 + q)]
                             * b[(m * 2 + q) * chi + r];
                    }
                }
                a[(l * 2 + p) * chi + m] -= lr * acc;
            }
        }
    }
    return energy;
}
