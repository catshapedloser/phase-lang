pub qkernel vqe_ansatz(theta: f64) -> [bool; 2] {
  let mut q = qreg<2>()
  h(&mut q[0])
  rz(&mut q[0], theta)
  cnot(&mut q[0], &mut q[1])
  h(&mut q[0])
  h(&mut q[1])
  measure_all(q)
}

pub fn estimate_zz(theta: f64, shots: usize) -> f64
  requires shots > 0
{
  let sum = par reduce(+, 0.0) for _s in 0..shots {
    let bits = vqe_ansatz(theta)
    if bits[0] == bits[1] { 1.0 } else { -1.0 }
  }
  sum / (shots as f64)
}

pub fn vqe_step(theta: f64, lr: f64, shots: usize) -> f64
  requires shots > 0
{
  let shift = 1.57079632679
  let g = 0.5 * (estimate_zz(theta + shift, shots) - estimate_zz(theta - shift, shots))
  theta - lr * g
}
