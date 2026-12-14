// Bench 4.3A: N=20 6-layer VQE via Phase V4 Fused-Permutation + ARMv8.3 FCMA (`phase_qreg_v4_fused_perm`)
extern "C" {
  fn phase_aligned_alloc(align: usize, size: usize) -> *mut u8;
  fn phase_aligned_free(ptr: *mut u8);
  fn phase_qreg_pool_create(max_qubits: u32, max_slots: usize) -> *mut u8;
  fn phase_qreg_pool_destroy(pool: *mut u8);
  fn phase_qreg_v4_fused_perm_pooled(
    psi: *mut f64,
    tmp: *mut f64,
    n_qubits: u32,
    layers: u32,
    angles: *f64,
    use_gcd: i32,
    external_pool: *mut u8,
  );
}

pub fn main() {
  region r {
    let n: usize = 20
    let layers: usize = 6
    let n_amps: usize = 1048576
    let n_ang: usize = layers * n * 3usize

    let angles = alloc<f64>(n_ang) in r
    for i in 0usize..n_ang {
      angles[i] = sin(((i + 1usize) as f64) * 0.37) * 1.1
    }

    let buf_bytes: usize = 2usize * n_amps * 8usize
    let psi = phase_aligned_alloc(128usize, buf_bytes) as *mut f64
    let tmp = phase_aligned_alloc(128usize, buf_bytes) as *mut f64
    let pool = phase_qreg_pool_create(20u32, 32usize)

    // Warmup
    for i in 0usize..(2usize * n_amps) {
      unsafe {
        *(((psi as usize) + i * 8usize) as *mut f64) = 0.0
        *(((tmp as usize) + i * 8usize) as *mut f64) = 0.0
      }
    }
    unsafe { *(psi as *mut f64) = 1.0 }
    phase_qreg_v4_fused_perm_pooled(psi, tmp, 20u32, 6u32, &angles[0] as *f64, 1i32, pool)

    let iters: usize = 8
    let t0 = now_ns()
    for _it in 0usize..iters {
      for i in 0usize..(2usize * n_amps) {
        unsafe { *(((psi as usize) + i * 8usize) as *mut f64) = 0.0 }
      }
      unsafe { *(psi as *mut f64) = 1.0 }
      phase_qreg_v4_fused_perm_pooled(psi, tmp, 20u32, 6u32, &angles[0] as *f64, 1i32, pool)
    }
    let t1 = now_ns()
    let ms = ((t1 - t0) as f64) / 1.0e6 / (iters as f64)

    let mut norm2: f64 = 0.0
    let mut zz: f64 = 0.0
    let m19: usize = 1usize << 19usize
    for i in 0usize..n_amps {
      let mut re: f64 = 0.0
      let mut im: f64 = 0.0
      unsafe {
        re = *(((psi as usize) + (2usize * i) * 8usize) as *f64)
        im = *(((psi as usize) + (2usize * i + 1usize) * 8usize) as *f64)
      }
      let p = re * re + im * im
      norm2 += p
      let b0 = (i & 1usize) != 0usize
      let b19 = (i & m19) != 0usize
      if b0 == b19 {
        zz += p
      } else {
        zz -= p
      }
    }
    assert abs(norm2 - 1.0) < 1e-12

    // Spot check deterministic amplitude psi[0] & psi[1] for cross-engine exactness
    let mut a0_re: f64 = 0.0
    let mut a0_im: f64 = 0.0
    let mut a1_re: f64 = 0.0
    unsafe {
      a0_re = *(psi as *f64)
      a0_im = *(((psi as usize) + 8usize) as *f64)
      a1_re = *(((psi as usize) + 16usize) as *f64)
    }

    print_f64(ms)
    print_f64(zz)
    print_f64(norm2)
    print_f64(a0_re)
    print_f64(a0_im)
    print_f64(a1_re)

    phase_qreg_pool_destroy(pool)
    phase_aligned_free(psi as *mut u8)
    phase_aligned_free(tmp as *mut u8)
  }
}
