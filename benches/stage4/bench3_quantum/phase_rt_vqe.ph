// Bench 4.3A Baseline: N=20 6-layer VQE via Stage 2 `phase_rt.c` (`phase_qreg_*`)
extern "C" {
  fn phase_qreg_new(num_qubits: u32) -> *mut u8;
  fn phase_qreg_free(qr: *mut u8);
  fn phase_qreg_h(qr: *mut u8, q: u32);
  fn phase_qreg_rx(qr: *mut u8, q: u32, theta: f64);
  fn phase_qreg_ry(qr: *mut u8, q: u32, theta: f64);
  fn phase_qreg_rz(qr: *mut u8, q: u32, theta: f64);
  fn phase_qreg_cnot(qr: *mut u8, ctrl: u32, targ: u32);
  fn phase_qreg_exp_zz(qr: *u8, q0: u32, q1: u32) -> f64;
}

fn run_rt_vqe(angles: &[f64], n: usize, layers: usize) -> f64 {
  let qr = phase_qreg_new(n as u32)
  let mut aidx: usize = 0
  for l in 0usize..layers {
    for q in 0usize..n {
      if l == 0usize {
        phase_qreg_h(qr, q as u32)
      }
      phase_qreg_ry(qr, q as u32, angles[aidx])
      phase_qreg_rz(qr, q as u32, angles[aidx + 1usize])
      phase_qreg_rx(qr, q as u32, angles[aidx + 2usize])
      aidx += 3usize
    }
    for q in 0usize..(n - 1usize) {
      phase_qreg_cnot(qr, q as u32, (q + 1usize) as u32)
    }
  }
  let zz = phase_qreg_exp_zz(qr as *u8, 0u32, 19u32)
  phase_qreg_free(qr)
  zz
}

pub fn main() {
  region r {
    let n: usize = 20
    let layers: usize = 6
    let n_ang: usize = layers * n * 3usize
    let angles = alloc<f64>(n_ang) in r
    for i in 0usize..n_ang {
      angles[i] = sin(((i + 1usize) as f64) * 0.37) * 1.1
    }

    let _ = run_rt_vqe(angles, n, layers)
    let iters: usize = 2
    let t0 = now_ns()
    let mut zz: f64 = 0.0
    for _it in 0usize..iters {
      zz = run_rt_vqe(angles, n, layers)
    }
    let t1 = now_ns()
    let ms = ((t1 - t0) as f64) / 1.0e6 / (iters as f64)
    print_f64(ms)
    print_f64(zz)
    print_f64(1.0)
  }
}
