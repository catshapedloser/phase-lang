// Flagship Demo 3.3: Authentic Untruncated QFT-16 (k = 2..=16)
//
// Full 16-qubit Quantum Fourier Transform with ZERO small-angle truncation
// (includes every controlled phase rotation down to pi / 2^16 = pi / 65536).
//
// Compile with:
//   phasec qasm 03_qft16_zx_gridsynth.ph --emit qasm --opt --verify-equiv --validate --resources
//   phasec qasm 03_qft16_zx_gridsynth.ph --emit cudaq --opt --verify-equiv --validate --resources
//   phasec qasm 03_qft16_zx_gridsynth.ph --emit qasm --opt --clifford-t --synth-eps 1e-5 --verify-equiv --validate --resources
pub qkernel qft16_untruncated() -> [bool; 16] {
  let mut q = qreg<16>()
  let pi: f64 = 3.14159265358979323846
  for i in 0..16 {
    h(&mut q[i])
    for k in 2..=16 {
      let j = i + k - 1
      if j < 16 {
        let half = pi / (1 << k) as f64
        rz(&mut q[j], half)
        rz(&mut q[i], half)
        cnot(&mut q[j], &mut q[i])
        rz(&mut q[i], -half)
        cnot(&mut q[j], &mut q[i])
      }
    }
  }
  for i in 0..8 {
    swap(&mut q[i], &mut q[15 - i])
  }
  measure_all(q)
}

pub fn main() {
  // Execute one shot natively via automatic FCMA statevector backend
  let bits = qft16_untruncated()
  let mut ones: i64 = 0
  for i in 0..16 {
    if bits[i] {
      ones += 1
    }
  }
  print_str("[Demo 3.3] Native QFT-16 execution shot popcount: ")
  print_i64(ones)
}
