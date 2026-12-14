// Stage 4 Example 3: Multi-Qubit Variational QKernel (OpenQASM 3.0 / CUDA-Q Export) + MPS VQE Grad & Clifford QEC
#repr(C)
copy struct VqeGate {
  kind: i32
  q0: usize
  q1: usize
  param_idx: i32
}

#repr(C)
copy struct IsingHam {
  n_qubits: usize
  hx: *f64
  hz: *f64
  jzz: *f64
}

#repr(C)
copy struct MpsAdResult {
  grads: *mut f64
  n_params: usize
  energy: f64
  chi_psi: usize
  chi_lam: usize
  initial_trunc_err: f64
  trunc_err: f64
  fallback_triggered: bool
  warning: [u8; 256]
}

extern "C" {
  fn phase_mps_vqe_grad(
    reg: *mut u8,
    n_qubits: usize,
    chi_psi: usize,
    gates: *VqeGate,
    n_gates: usize,
    theta: *f64,
    n_params: usize,
    ham: *IsingHam,
    out: *mut MpsAdResult,
  ) -> i32;
  fn phase_region_enter() -> *mut u8;
  fn phase_region_exit(r: *mut u8);
  fn phase_clifford_new(num_qubits: u32) -> *mut u8;
  fn phase_clifford_free(tab: *mut u8);
  fn phase_clifford_h(tab: *mut u8, q: u32);
  fn phase_clifford_cnot(tab: *mut u8, ctrl: u32, targ: u32);
  fn phase_clifford_expect_z(tab: *mut u8, q: u32) -> i32;
  fn phase_clifford_memory_bytes(tab: *mut u8) -> usize;
}

pub qkernel vqe_4q(theta0: f64, theta1: f64) -> [bool; 4] {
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

pub fn main() {
  // 1. MPS VQE Adjoint AD with region-allocated gradients
  region r {
    let reg = phase_region_enter()
    let hx: [f64; 4] = [0.3, -0.2, 0.4, -0.1]
    let hz: [f64; 4] = [0.5, 0.1, -0.3, 0.2]
    let jzz: [f64; 3] = [0.8, -0.6, 0.7]
    let ham = IsingHam(4usize, &hx[0] as *f64, &hz[0] as *f64, &jzz[0] as *f64)

    let gates: [VqeGate; 12] = [
      VqeGate(0i32, 0usize, 0usize, -1i32),
      VqeGate(3i32, 0usize, 0usize, 0i32),
      VqeGate(3i32, 1usize, 0usize, 1i32),
      VqeGate(3i32, 2usize, 0usize, 2i32),
      VqeGate(3i32, 3usize, 0usize, 3i32),
      VqeGate(5i32, 0usize, 1usize, -1i32),
      VqeGate(5i32, 1usize, 2usize, -1i32),
      VqeGate(5i32, 2usize, 3usize, -1i32),
      VqeGate(4i32, 0usize, 0usize, 4i32),
      VqeGate(4i32, 1usize, 0usize, 5i32),
      VqeGate(4i32, 2usize, 0usize, 6i32),
      VqeGate(4i32, 3usize, 0usize, 7i32),
    ]
    let theta: [f64; 8] = [0.3, 0.5, 0.7, 0.9, -0.2, 0.4, -0.6, 0.8]
    let res = alloc<MpsAdResult>(1usize) in r
    let rc = phase_mps_vqe_grad(
      reg, 4usize, 8usize, &gates[0] as *VqeGate, 12usize,
      &theta[0] as *f64, 8usize, &ham as *IsingHam, &mut res[0] as *mut MpsAdResult
    )
    assert rc == 0i32
    assert res[0].chi_lam >= 3usize * res[0].chi_psi

    // 2. Clifford stabilizer tableau 64-qubit GHZ state
    let tab = phase_clifford_new(64u32)
    phase_clifford_h(tab, 0u32)
    for q in 0u32..63u32 {
      phase_clifford_cnot(tab, q, q + 1u32)
    }
    assert phase_clifford_expect_z(tab, 0u32) == 0i32
    let cmem = phase_clifford_memory_bytes(tab)
    phase_clifford_free(tab)

    print_f64(res[0].energy)
    print_i64(res[0].chi_lam as i64)
    print_i64(cmem as i64)
    phase_region_exit(reg)
  }
}
