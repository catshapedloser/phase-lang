// Stage 4 Example 1: High-Dimensional MPS Compression (N=24 & N=26 GHZ + Brick-Wall + Bell Entropy)
pub fn main() {
  let s2: f64 = 0.70710678118654752440
  let h_gate: [f64; 8] = [
    s2, 0.0, s2, 0.0,
    s2, 0.0, -s2, 0.0,
  ]
  let cnot_gate: [f64; 32] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
  ]
  let z_op: [f64; 8] = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, -1.0, 0.0,
  ]

  // 1. Bell state entanglement entropy == ln(2)
  let mut bell = mps<f64>[2usize; 4usize]()
  bell.apply_1q(0usize, &h_gate)
  bell.apply_2q_svd(0usize, &cnot_gate, 4usize, 1e-14)
  let ent = bell.bond_entropy(0usize)
  assert abs(ent - 0.6931471805599453) < 1e-12
  assert abs(bell.exp_zz(0usize, 1usize) - 1.0) < 1e-12
  assert abs(bell.expectation_local(0usize, &z_op)) < 1e-12

  // 2. N=24 GHZ state (dense statevector would be 2^24 * 16B = 256 MiB)
  let mut ghz24 = Mps::zeros(24usize, 16usize)
  ghz24.apply_1q(0usize, &h_gate)
  for q in 0usize..23usize {
    ghz24.apply_2q_svd(q, &cnot_gate, 16usize, 1e-14)
  }
  let zz24 = ghz24.exp_zz(0usize, 23usize)
  let pb24 = ghz24.peak_bytes()
  let terr24 = ghz24.truncation_error()
  assert abs(zz24 - 1.0) < 1e-12
  assert abs(ghz24.norm2() - 1.0) < 1e-12
  assert terr24 < 1e-12
  assert pb24 < 1048576usize

  // 3. N=26 GHZ state (dense statevector would be 2^26 * 16B = 1 GiB)
  let mut ghz26 = Mps::zeros(26usize, 16usize)
  ghz26.apply_1q(0usize, &h_gate)
  for q in 0usize..25usize {
    ghz26.apply_2q_svd(q, &cnot_gate, 16usize, 1e-14)
  }
  let zz26 = ghz26.exp_zz(0usize, 25usize)
  let pb26 = ghz26.peak_bytes()
  assert abs(zz26 - 1.0) < 1e-12
  assert abs(ghz26.norm2() - 1.0) < 1e-12
  assert pb26 < 1048576usize

  print_f64(ent)
  print_f64(zz24)
  print_i64(pb24 as i64)
  print_f64(zz26)
  print_i64(pb26 as i64)
}
