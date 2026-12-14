pub fn mps_bond_energy(a: &[f64], b: &[f64], h: &[f64], chi: usize) -> f64 {
    let mut psi = vec![0.0f64; chi * 4 * chi];
    for l in 0..chi {
        for p in 0..2 {
            for q in 0..2 {
                for r in 0..chi {
                    let mut sum = 0.0;
                    for m in 0..chi {
                        sum += a[(l * 2 + p) * chi + m] * b[(m * 2 + q) * chi + r];
                    }
                    psi[((l * chi + r) * 4) + (p * 2 + q)] = sum;
                }
            }
        }
    }
    let mut energy = 0.0;
    for lr in 0..(chi * chi) {
        let base = lr * 4;
        for s1 in 0..4 {
            let mut h_row = 0.0;
            for s2 in 0..4 {
                h_row += h[s1 * 4 + s2] * psi[base + s2];
            }
            energy += psi[base + s1] * h_row;
        }
    }
    energy
}

pub fn mps_gd_step(a: &mut [f64], b: &[f64], h: &[f64], chi: usize, lr: f64) -> f64 {
    let mut psi = vec![0.0f64; chi * 4 * chi];
    for l in 0..chi {
        for p in 0..2 {
            for q in 0..2 {
                for r in 0..chi {
                    let mut sum = 0.0;
                    for m in 0..chi {
                        sum += a[(l * 2 + p) * chi + m] * b[(m * 2 + q) * chi + r];
                    }
                    psi[((l * chi + r) * 4) + (p * 2 + q)] = sum;
                }
            }
        }
    }
    let mut dpsi = vec![0.0f64; chi * 4 * chi];
    let mut energy = 0.0;
    for lr_idx in 0..(chi * chi) {
        let base = lr_idx * 4;
        for s1 in 0..4 {
            let mut row = 0.0;
            for s2 in 0..4 {
                row += (h[s1 * 4 + s2] + h[s2 * 4 + s1]) * psi[base + s2];
            }
            dpsi[base + s1] = row;
            energy += 0.5 * psi[base + s1] * row;
        }
    }
    let mut ga = vec![0.0f64; a.len()];
    for l in 0..chi {
        for p in 0..2 {
            for m in 0..chi {
                let mut acc = 0.0;
                for q in 0..2 {
                    for r in 0..chi {
                        acc += dpsi[((l * chi + r) * 4) + (p * 2 + q)]
                            * b[(m * 2 + q) * chi + r];
                    }
                }
                ga[(l * 2 + p) * chi + m] = acc;
            }
        }
    }
    for i in 0..a.len() {
        a[i] -= lr * ga[i];
    }
    energy
}
