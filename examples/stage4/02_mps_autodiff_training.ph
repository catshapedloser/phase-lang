// Stage 4 Example 2: Tensor Contraction, Reshape & Region-Scoped Reverse-Mode `grad` Autodiff
pub fn mps_bond_energy(
  a: &tensor<f64>[chi, 2, chi],
  b: &tensor<f64>[chi, 2, chi],
  h: &tensor<f64>[4, 4],
  chi: usize,
) -> f64 {
  region r {
    let psi = contract(a[l, p, m] * b[m, q, r] -> [l, r, p, q])
    let flat = psi.reshape([chi * chi, 4usize])
    let hpsi = flat @ h
    let f = flat.as_flat()
    let hp = hpsi.as_flat()
    par reduce(+, 0.0) for idx in 0usize..(chi * chi * 4usize) {
      f[idx] * hp[idx]
    }
  }
}

pub fn mps_gd_step(
  a: &mut tensor<f64>[chi, 2, chi],
  b: &tensor<f64>[chi, 2, chi],
  h: &tensor<f64>[4, 4],
  chi: usize,
  lr: f64,
) -> f64 {
  region r {
    let (e, ga) = grad(|x| mps_bond_energy(x, b, h, chi), a)
    let af = a.as_flat_mut()
    let gf = ga.as_flat()
    par for i in 0usize..af.len {
      af[i] -= lr * gf[i]
    }
    e
  }
}

pub fn main() {
  region r {
    let chi: usize = 2
    let mut a = tensor<f64>[chi, 2, chi](0.0)
    let mut b = tensor<f64>[chi, 2, chi](0.0)
    let mut h = tensor<f64>[4, 4](0.0)

    let af = a.as_flat_mut()
    let bf = b.as_flat_mut()
    let hf = h.as_flat_mut()
    for i in 0usize..af.len {
      af[i] = ((i % 5usize) as f64) * 0.15 + 0.1
      bf[i] = ((i % 3usize) as f64) * 0.2 - 0.1
    }
    // Positive-definite diagonal Hamiltonian H = diag(1, 2, 3, 4)
    hf[0] = 1.0
    hf[5] = 2.0
    hf[10] = 3.0
    hf[15] = 4.0

    let e0 = mps_gd_step(&mut a, &b, &h, chi, 0.05)
    let e1 = mps_gd_step(&mut a, &b, &h, chi, 0.05)
    assert e1 < e0

    // Scalar grad sanity check
    let (fv, fg) = grad(|x| x * x + 3.0 * x + 1.0, 2.0)
    assert abs(fv - 11.0) < 1e-12
    assert abs(fg - 7.0) < 1e-5

    print_f64(e0)
    print_f64(e1)
    print_f64(fg)
  }
}
