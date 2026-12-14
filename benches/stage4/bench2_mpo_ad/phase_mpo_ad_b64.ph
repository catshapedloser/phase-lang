// Bench 4.2 Phase 4096 -> 4096 MpoLinear + MpoAdRegion (batch = 64, Zero Accelerate)
#repr(C)
copy struct PhaseMpoGrads {
  dx: *mut f32
  dg: [*mut f32; 4]
  dw_rtl: [*mut f32; 4]
  dx_len: usize
  core_len: [usize; 4]
}

extern "C" {
  fn phase_region_enter() -> *mut u8;
  fn phase_region_reset(r: *mut u8);
  fn phase_region_exit(r: *mut u8);
  fn phase_mpo_linear_create(dims: *usize, ranks: *usize, seed: u64) -> *mut u8;
  fn phase_mpo_linear_free(mpo: *mut u8);
  fn phase_mpo_linear_total_params(mpo: *u8) -> usize;
  fn phase_mpo_ad_region_create(reg: *mut u8) -> *mut u8;
  fn phase_mpo_ad_region_free(ad: *mut u8);
  fn phase_mpo_ad_forward(mpo: *u8, ad: *mut u8, x: *f32, y: *mut f32, batch: usize);
  fn phase_mpo_ad_backward(
    mpo: *u8, ad: *mut u8, grad_reg: *mut u8, x: *f32, dy: *f32, batch: usize, out: *mut PhaseMpoGrads
  ) -> i32;
}

pub fn main() {
  region r {
    let dims: [usize; 4] = [8usize, 8usize, 8usize, 8usize]
    let ranks: [usize; 5] = [1usize, 8usize, 8usize, 8usize, 1usize]
    let d_tot: usize = 4096
    let batch: usize = 64
    let mpo = phase_mpo_linear_create(&dims[0] as *usize, &ranks[0] as *usize, 999u64)
    let params = phase_mpo_linear_total_params(mpo as *u8)

    let tape_reg = phase_region_enter()
    let grad_reg = phase_region_enter()
    let ad = phase_mpo_ad_region_create(tape_reg)

    let x = alloc<f32>(batch * d_tot) in r
    let dy = alloc<f32>(batch * d_tot) in r
    let y = alloc<f32>(batch * d_tot) in r
    for i in 0usize..(batch * d_tot) {
      x[i] = ((i % 13usize) as f32) * 0.05f32 - 0.3f32
      dy[i] = ((i % 7usize) as f32) * 0.05f32 - 0.15f32
    }
    let grads = alloc<PhaseMpoGrads>(1usize) in r

    // Warmup
    phase_mpo_ad_forward(mpo as *u8, ad, &x[0] as *f32, &mut y[0] as *mut f32, batch)
    let _ = phase_mpo_ad_backward(
      mpo as *u8, ad, grad_reg, &x[0] as *f32, &dy[0] as *f32, batch, &mut grads[0] as *mut PhaseMpoGrads
    )
    phase_region_reset(grad_reg)

    let iters: usize = 50
    let mut chk: f64 = 0.0
    let t0 = now_ns()
    for _it in 0usize..iters {
      phase_mpo_ad_forward(mpo as *u8, ad, &x[0] as *f32, &mut y[0] as *mut f32, batch)
      let rc = phase_mpo_ad_backward(
        mpo as *u8, ad, grad_reg, &x[0] as *f32, &dy[0] as *f32, batch, &mut grads[0] as *mut PhaseMpoGrads
      )
      assert rc == 0i32
      let mut g0: f64 = 0.0
      unsafe { g0 = (*(grads[0].dx)) as f64 }
      chk += (y[0] as f64) + g0
      phase_region_reset(grad_reg)
    }
    let t1 = now_ns()
    let ms = ((t1 - t0) as f64) / 1.0e6 / (iters as f64)

    print_f64(ms)
    print_i64(params as i64)
    print_f64(chk)

    phase_mpo_ad_region_free(ad)
    phase_region_exit(grad_reg)
    phase_region_exit(tape_reg)
    phase_mpo_linear_free(mpo)
  }
}
