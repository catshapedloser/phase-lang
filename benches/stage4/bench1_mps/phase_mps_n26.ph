// Bench 4.1 Phase MPS N=26 (chi=16, 4-layer brick-wall vs 1,024 MiB dense statevector)
fn run_mps_circuit(n: usize, chi: usize) -> (f64, f64, f64, usize) {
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
  let mut state = Mps::zeros(n, chi)
  for q in 0usize..n {
    state.apply_1q(q, &h_gate)
  }
  for layer in 0usize..4usize {
    for q in 0usize..n {
      let thy = 0.31 * ((q + 1usize) as f64) + 0.17 * (layer as f64)
      let thz = -0.23 * ((q + 1usize) as f64) + 0.11 * (layer as f64)
      let cy = cos(0.5 * thy)
      let sy = sin(0.5 * thy)
      let cz = cos(0.5 * thz)
      let sz = sin(0.5 * thz)
      let ry: [f64; 8] = [cy, 0.0, -sy, 0.0, sy, 0.0, cy, 0.0]
      let rz: [f64; 8] = [cz, -sz, 0.0, 0.0, 0.0, 0.0, cz, sz]
      state.apply_1q(q, &ry)
      state.apply_1q(q, &rz)
    }
    let mut q = layer % 2usize
    while q + 1usize < n {
      state.apply_2q_svd(q, &cnot_gate, chi, 1e-14)
      q += 2usize
    }
  }
  let zz = state.exp_zz(0usize, n - 1usize)
  let norm2 = state.norm2()
  let terr = state.truncation_error()
  let pb = state.peak_bytes()
  (norm2, terr, zz, pb)
}

pub fn main() {
  let n: usize = 26
  let chi: usize = 16
  let (w0, w1, w2, w3) = run_mps_circuit(n, chi)
  assert w0 > 0.0 && w1 >= 0.0 && w2 <= 2.0 && w3 > 0usize

  let iters: usize = 400
  let t0 = now_ns()
  let mut norm2: f64 = 0.0
  let mut terr: f64 = 0.0
  let mut zz: f64 = 0.0
  let mut pb: usize = 0
  for _it in 0usize..iters {
    let (n2, te, z, p) = run_mps_circuit(n, chi)
    norm2 = n2
    terr = te
    zz = z
    pb = p
  }
  let t1 = now_ns()
  let ms = ((t1 - t0) as f64) / 1.0e6 / (iters as f64)

  assert abs(norm2 - 1.0) < 1e-10
  assert terr < 1e-10
  print_f64(ms)
  print_f64(norm2)
  print_f64(terr)
  print_f64(zz)
  print_i64(pb as i64)
}
