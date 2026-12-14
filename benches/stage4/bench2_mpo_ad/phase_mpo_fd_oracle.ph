// Bench 4.2 FD Oracle: verifies MpoAdRegion reverse-mode gradients in region vs central finite differences (< 1e-4)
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
  fn phase_mpo_linear_core_len(mpo: *u8, k: usize) -> usize;
  fn phase_mpo_linear_get_core_ltr(mpo: *u8, k: usize, out: *mut f32);
  fn phase_mpo_linear_set_core_ltr(mpo: *mut u8, k: usize, inp: *f32);
  fn phase_mpo_linear_forward_fast(mpo: *u8, x: *f32, y: *mut f32, batch: usize);
  fn phase_mpo_ad_region_create(reg: *mut u8) -> *mut u8;
  fn phase_mpo_ad_region_free(ad: *mut u8);
  fn phase_mpo_ad_forward(mpo: *u8, ad: *mut u8, x: *f32, y: *mut f32, batch: usize);
  fn phase_mpo_ad_backward(
    mpo: *u8, ad: *mut u8, grad_reg: *mut u8, x: *f32, dy: *f32, batch: usize, out: *mut PhaseMpoGrads
  ) -> i32;
}

fn eval_loss(mpo: *u8, x: &[f32], dy: &[f32], y: &mut [f32], batch: usize) -> f64 {
  phase_mpo_linear_forward_fast(mpo, &x[0] as *f32, &mut y[0] as *mut f32, batch)
  let mut acc: f64 = 0.0
  for i in 0usize..y.len {
    acc += (y[i] as f64) * (dy[i] as f64)
  }
  acc
}

pub fn main() {
  region r {
    let dims: [usize; 4] = [2usize, 3usize, 2usize, 3usize]
    let ranks: [usize; 5] = [1usize, 3usize, 5usize, 2usize, 1usize]
    let d_tot: usize = 36
    let batch: usize = 4
    let mpo = phase_mpo_linear_create(&dims[0] as *usize, &ranks[0] as *usize, 12345u64)

    let tape_reg = phase_region_enter()
    let grad_reg = phase_region_enter()
    let ad = phase_mpo_ad_region_create(tape_reg)

    let x = alloc<f32>(batch * d_tot) in r
    let dy = alloc<f32>(batch * d_tot) in r
    let y = alloc<f32>(batch * d_tot) in r
    let yt = alloc<f32>(batch * d_tot) in r
    for i in 0usize..(batch * d_tot) {
      x[i] = (((i * 7usize + 3usize) % 19usize) as f32) * 0.05f32 - 0.45f32
      dy[i] = (((i * 11usize + 5usize) % 17usize) as f32) * 0.05f32 - 0.4f32
    }

    phase_mpo_ad_forward(mpo as *u8, ad, &x[0] as *f32, &mut y[0] as *mut f32, batch)
    let grads = alloc<PhaseMpoGrads>(1usize) in r
    let rc = phase_mpo_ad_backward(
      mpo as *u8, ad, grad_reg, &x[0] as *f32, &dy[0] as *f32, batch, &mut grads[0] as *mut PhaseMpoGrads
    )
    assert rc == 0i32

    let eps: f32 = 1.0e-3f32
    let mut max_err: f64 = 0.0
    let dx_ptr = grads[0].dx
    for i in 0usize..(batch * d_tot) {
      let orig = x[i]
      x[i] = orig + eps
      let lp = eval_loss(mpo as *u8, x, dy, yt, batch)
      x[i] = orig - eps
      let lm = eval_loss(mpo as *u8, x, dy, yt, batch)
      x[i] = orig
      let fd = (lp - lm) / (2.0 * (eps as f64))
      let mut g_val: f64 = 0.0
      unsafe { g_val = (*(((dx_ptr as usize) + i * 4usize) as *f32)) as f64 }
      let e = abs(g_val - fd)
      if e > max_err { max_err = e }
    }

    let core_buf = alloc<f32>(256usize) in r
    for k in 0usize..4usize {
      let clen = phase_mpo_linear_core_len(mpo as *u8, k)
      phase_mpo_linear_get_core_ltr(mpo as *u8, k, &mut core_buf[0] as *mut f32)
      let dg_ptr = grads[0].dg[k]
      for idx in 0usize..clen {
        let orig = core_buf[idx]
        core_buf[idx] = orig + eps
        phase_mpo_linear_set_core_ltr(mpo as *mut u8, k, &core_buf[0] as *f32)
        let lp = eval_loss(mpo as *u8, x, dy, yt, batch)
        core_buf[idx] = orig - eps
        phase_mpo_linear_set_core_ltr(mpo as *mut u8, k, &core_buf[0] as *f32)
        let lm = eval_loss(mpo as *u8, x, dy, yt, batch)
        core_buf[idx] = orig
        phase_mpo_linear_set_core_ltr(mpo as *mut u8, k, &core_buf[0] as *f32)
        let fd = (lp - lm) / (2.0 * (eps as f64))
        let mut g_val: f64 = 0.0
        unsafe { g_val = (*(((dg_ptr as usize) + idx * 4usize) as *f32)) as f64 }
        let e = abs(g_val - fd)
        if e > max_err { max_err = e }
      }
    }

    assert max_err < 1.0e-4
    print_f64(max_err)

    phase_mpo_ad_region_free(ad)
    phase_region_reset(grad_reg)
    phase_region_exit(grad_reg)
    phase_region_exit(tape_reg)
    phase_mpo_linear_free(mpo)
  }
}
