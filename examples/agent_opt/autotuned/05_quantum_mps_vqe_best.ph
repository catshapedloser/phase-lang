pub qkernel vqe_4q_ansatz(theta0: f64, theta1: f64) -> [bool; 4] {
  let mut q = qreg<4>()
  for i in 0..4 {
    h(&mut q[i])
    ry(&mut q[i], theta0)
  }
  for j in 0..3 {
    cnot(&mut q[j], &mut q[j + 1])
  }
  for i in 0..4 {
    rz(&mut q[i], theta1)
  }
  measure_all(q)
}

#simd
#schedule("sme2_gcd")
#unroll(4)
#fuse(3)
#assume_contracts
pub fn vqe_ising_shot_batch(angles: &[f64], couplings: &[f64], energies: &mut [f64], n_shots: usize, n_terms: usize)
  requires angles.len == n_shots && couplings.len == n_terms && energies.len == n_shots
{
  par for s in 0..n_shots {
    let th = angles[s]
    let mut e0 = 0.0
    let mut e1 = 0.0
    let mut e2 = 0.0
    let mut e3 = 0.0
    let c0 = cos(th)
    let s0 = sin(th)
    let mut c_val = c0
    let mut s_val = s0
    for t in 0..n_terms {
      let j_t = couplings[t]
      let next_c = c_val * 0.99609375 - s_val * 0.087890625
      let next_s = s_val * 0.99609375 + c_val * 0.087890625
      c_val = next_c
      s_val = next_s
      let c2 = c_val * c_val - s_val * s_val
      let cs = c_val * s_val
      e0 += j_t * c2
      e1 += 0.5 * j_t * cs
      e2 += 0.25 * j_t * (c2 * c0 + cs * s0)
      e3 += 0.125 * j_t * (cs * c0 - c2 * s0)
    }
    energies[s] = e0 + e1 + e2 + e3
  }
}

pub fn mean_energy(energies: &[f64], n_shots: usize) -> f64
  requires energies.len == n_shots
{
  let sum = par reduce(+, 0.0) for s in 0..n_shots {
    energies[s]
  }
  sum / n_shots as f64
}

pub fn main() {
  let h_gate: [f64; 8] = [0.7071067811865475, 0.0, 0.7071067811865475, 0.0, 0.7071067811865475, 0.0, -0.7071067811865475, 0.0]
  let cnot_gate: [f64; 32] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
  let mut mps16 = mps<f64>[16usize; 8usize]()
  mps16.apply_1q(0usize, &h_gate)
  for q in 0usize..15usize {
    mps16.apply_2q_svd(q, &cnot_gate, 8usize, 1e-12)
  }
  let mps_zz = mps16.exp_zz(0usize, 15usize)
  if abs(mps_zz - 1.0) >= 1e-9 {
    print_f64(-9999.0)
  }
  let mut q_parity = 0.0
  for qshot in 0..8 {
    let bits = vqe_4q_ansatz(0.35 + qshot as f64 * 0.05, 0.25)
    let p_term = if bits[0] == bits[3] {
      1.0
    } else {
      -1.0
    }
    q_parity += p_term
  }
  region qsim {
    let n_shots: usize = 262144
    let n_terms: usize = 96
    let angles = alloc<f64>(n_shots) in qsim
    let couplings = alloc<f64>(n_terms) in qsim
    let energies = alloc<f64>(n_shots) in qsim
    for s in 0..n_shots {
      angles[s] = 0.15 + (s % 1024usize) as f64 * 0.0012
    }
    for t in 0..n_terms {
      couplings[t] = if t % 2usize == 0usize {
        0.75
      } else {
        -0.5
      }
    }
    let mut total_e = q_parity * 0.0001
    for ep in 0..12 {
      vqe_ising_shot_batch(angles, couplings, energies, n_shots, n_terms)
      total_e += mean_energy(energies, n_shots) * (1.0 + ep as f64 * 0.01)
    }
    print_f64(total_e + mps_zz)
  }
}
