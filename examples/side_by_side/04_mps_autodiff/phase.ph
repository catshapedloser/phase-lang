pub fn mps_bond_energy(
  a: &tensor<f64>[chi, 2, chi],
  b: &tensor<f64>[chi, 2, chi],
  h: &tensor<f64>[4, 4],
  chi: usize,
) -> f64 {
  region r {
    let psi = contract(a[l, p, m] * b[m, q, r] -> [l, r, p, q])
    let flat = psi.reshape([chi * chi, 4])
    let hpsi = flat @ h
    let f = flat.as_flat()
    let hp = hpsi.as_flat()
    par reduce(+, 0.0) for idx in 0..(chi * chi * 4) {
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
    par for i in 0..af.len {
      af[i] -= lr * gf[i]
    }
    e
  }
}
