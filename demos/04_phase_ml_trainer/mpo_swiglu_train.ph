// Phase v2 Flagship Demo 4 — Matched Standalone 2-Layer Residual MpoSwiGLU Trainer
// Matches `bench_dense_baseline.cpp` 1-to-1 (`D = 4096 = 8x8x8x8`, `B = 16`, 80 AdamW steps)
// for apples-to-apples `/usr/bin/time -l` peak RAM & step time benchmarking!
// 100% pure native Phase — ZERO `extern "C"`!
fn silu_f32(z: f32) -> f32 {
  let cz: f64 = if z > 15.0f32 {
    15.0f64
  } else if z < -15.0f32 {
    -15.0f64
  } else {
    z as f64
  }
  let sig: f64 = 1.0f64 / (1.0f64 + exp(-cz))
  (z as f64 * sig) as f32
}

fn swiglu_fwd_and_bwd_elem(g: f32, u: f32, ds: f32, out_dg: &mut f32, out_du: &mut f32) {
  let is_clamped: bool = g > 15.0f32 || g < -15.0f32
  let cz: f64 = if g > 15.0f32 {
    15.0f64
  } else if g < -15.0f32 {
    -15.0f64
  } else {
    g as f64
  }
  let sig: f64 = 1.0f64 / (1.0f64 + exp(-cz))
  let silu_g: f64 = g as f64 * sig
  let dsilu_dg: f64 = if is_clamped {
    sig
  } else {
    sig * (1.0f64 + g as f64 * (1.0f64 - sig))
  }
  *out_dg = (ds as f64 * u as f64 * dsilu_dg) as f32
  *out_du = (ds as f64 * silu_g) as f32
}

fn free_mpo6(h0: i64, h1: i64, h2: i64, h3: i64, h4: i64, h5: i64) {
  if h0 >= 1i64 {
    let _r0: i32 = mpo_free(h0)
  }
  if h1 >= 1i64 {
    let _r1: i32 = mpo_free(h1)
  }
  if h2 >= 1i64 {
    let _r2: i32 = mpo_free(h2)
  }
  if h3 >= 1i64 {
    let _r3: i32 = mpo_free(h3)
  }
  if h4 >= 1i64 {
    let _r4: i32 = mpo_free(h4)
  }
  if h5 >= 1i64 {
    let _r5: i32 = mpo_free(h5)
  }
}

fn swiglu_forward_buf(gate: &[f32], up: &[f32], out: &mut [f32], n: usize)
  requires n <= gate.len && n <= up.len && n <= out.len
{
  par for i in 0usize..n {
    out[i] = silu_f32(gate[i]) * up[i]
  }
}

fn swiglu_backward_buf(gate: &[f32], up: &[f32], ds: &[f32], dg: &mut [f32], du: &mut [f32], n: usize)
  requires n <= gate.len && n <= up.len && n <= ds.len && n <= dg.len && n <= du.len
{
  par for i in 0usize..n {
    let mut g_val: f32 = 0.0f32
    let mut u_val: f32 = 0.0f32
    swiglu_fwd_and_bwd_elem(gate[i], up[i], ds[i], &mut g_val, &mut u_val)
    dg[i] = g_val
    du[i] = u_val
  }
}

fn sort_f64(arr: &mut [f64], n: usize)
  requires n <= arr.len
{
  for i in 1usize..n {
    let key: f64 = arr[i]
    let mut j: usize = i
    while j > 0usize && arr[j - 1usize] > key {
      arr[j] = arr[j - 1usize]
      j = j - 1usize
    }
    arr[j] = key
  }
}

pub fn main() -> i32 {
  let batch: usize = 16usize
  let dim: usize = 4096usize
  let bd: usize = batch * dim
  let wg1: i64 = mpo_create(8usize, 8usize, 8usize, 8usize, 8usize, 101u64)
  let wu1: i64 = mpo_create(8usize, 8usize, 8usize, 8usize, 8usize, 202u64)
  let wd1: i64 = mpo_create(8usize, 8usize, 8usize, 8usize, 8usize, 303u64)
  let wg2: i64 = mpo_create(8usize, 8usize, 8usize, 8usize, 8usize, 404u64)
  let wu2: i64 = mpo_create(8usize, 8usize, 8usize, 8usize, 8usize, 505u64)
  let wd2: i64 = mpo_create(8usize, 8usize, 8usize, 8usize, 8usize, 606u64)
  if wg1 < 1i64 || wu1 < 1i64 || wd1 < 1i64 || wg2 < 1i64 || wu2 < 1i64 || wd2 < 1i64 {
    free_mpo6(wg1, wu1, wd1, wg2, wu2, wd2)
    return 1i32
  }
  let total_mpo_params: i64 = mpo_total_params(wg1) * 6i64
  region train_data {
    let mut x_in = alloc<f32>(bd) in train_data
    let mut y_tgt = alloc<f32>(bd) in train_data
    let mut step_ms = alloc<f64>(48usize) in train_data
    for b in 0usize..batch {
      let fb: f64 = b as f64 + 1.0f64
      let phase_b: f64 = fb * 0.23f64
      for j in 0usize..dim {
        let fj: f64 = j as f64 * 0.015625f64
        let xv: f64 = 0.60f64 * sin(fj + phase_b) + 0.35f64 * cos(fj * 0.5f64 - phase_b * 0.7f64)
        let delta: f64 = 0.45f64 * sin(fj * 0.5f64 + phase_b * 1.1f64) + 0.25f64 * cos(fj * 0.25f64 + phase_b)
        let idx: usize = b * dim + j
        x_in[idx] = xv as f32
        y_tgt[idx] = (xv + delta) as f32
      }
    }
    let n_steps: usize = 80usize
    let inv_bd: f32 = 2.0f32 / bd as f32
    let mut loss_start: f64 = 0.0f64
    let mut loss_end: f64 = 0.0f64
    for step in 0usize..n_steps {
      let t0: u64 = now_ns()
      let lr: f32 = if step < 40usize {
        0.018f32
      } else {
        0.006f32
      }
      let wd: f32 = 0.0001f32
      region step_mem {
        let mut g1 = alloc<f32>(bd) in step_mem
        let mut u1 = alloc<f32>(bd) in step_mem
        let mut s1 = alloc<f32>(bd) in step_mem
        let mut d1 = alloc<f32>(bd) in step_mem
        let mut h1 = alloc<f32>(bd) in step_mem
        let mut g2 = alloc<f32>(bd) in step_mem
        let mut u2 = alloc<f32>(bd) in step_mem
        let mut s2 = alloc<f32>(bd) in step_mem
        let mut d2 = alloc<f32>(bd) in step_mem
        let mut y_out = alloc<f32>(bd) in step_mem
        let mut dy = alloc<f32>(bd) in step_mem
        let mut ds2 = alloc<f32>(bd) in step_mem
        let mut dg2 = alloc<f32>(bd) in step_mem
        let mut du2 = alloc<f32>(bd) in step_mem
        let mut dh1_g = alloc<f32>(bd) in step_mem
        let mut dh1_u = alloc<f32>(bd) in step_mem
        let mut dh1 = alloc<f32>(bd) in step_mem
        let mut ds1 = alloc<f32>(bd) in step_mem
        let mut dg1 = alloc<f32>(bd) in step_mem
        let mut du1 = alloc<f32>(bd) in step_mem
        let mut dx_tmp = alloc<f32>(bd) in step_mem
        if mpo_forward(wg1, x_in, g1, batch) != 0i32 {
          free_mpo6(wg1, wu1, wd1, wg2, wu2, wd2)
          return 2i32
        }
        if mpo_forward(wu1, x_in, u1, batch) != 0i32 {
          free_mpo6(wg1, wu1, wd1, wg2, wu2, wd2)
          return 3i32
        }
        swiglu_forward_buf(g1, u1, s1, bd)
        if mpo_forward(wd1, s1, d1, batch) != 0i32 {
          free_mpo6(wg1, wu1, wd1, wg2, wu2, wd2)
          return 4i32
        }
        par for i in 0usize..bd {
          h1[i] = x_in[i] + d1[i]
        }
        if mpo_forward(wg2, h1, g2, batch) != 0i32 {
          free_mpo6(wg1, wu1, wd1, wg2, wu2, wd2)
          return 5i32
        }
        if mpo_forward(wu2, h1, u2, batch) != 0i32 {
          free_mpo6(wg1, wu1, wd1, wg2, wu2, wd2)
          return 6i32
        }
        swiglu_forward_buf(g2, u2, s2, bd)
        if mpo_forward(wd2, s2, d2, batch) != 0i32 {
          free_mpo6(wg1, wu1, wd1, wg2, wu2, wd2)
          return 7i32
        }
        par for i in 0usize..bd {
          y_out[i] = h1[i] + d2[i]
        }
        let sum_sq: f64 = par reduce(+, 0.0f64) for i in 0usize..bd {
          let diff: f64 = (y_out[i] - y_tgt[i]) as f64
          diff * diff
        }
        let mse: f64 = sum_sq / bd as f64
        if !(mse >= 0.0f64) {
          free_mpo6(wg1, wu1, wd1, wg2, wu2, wd2)
          return 8i32
        }
        if step == 0usize {
          loss_start = mse
        }
        loss_end = mse
        par for i in 0usize..bd {
          dy[i] = (y_out[i] - y_tgt[i]) * inv_bd
        }
        if !(mpo_backward_adamw(wd2, s2, dy, ds2, batch, lr, wd) >= 0.0f64) {
          free_mpo6(wg1, wu1, wd1, wg2, wu2, wd2)
          return 8i32
        }
        swiglu_backward_buf(g2, u2, ds2, dg2, du2, bd)
        if !(mpo_backward_adamw(wg2, h1, dg2, dh1_g, batch, lr, wd) >= 0.0f64) {
          free_mpo6(wg1, wu1, wd1, wg2, wu2, wd2)
          return 9i32
        }
        if !(mpo_backward_adamw(wu2, h1, du2, dh1_u, batch, lr, wd) >= 0.0f64) {
          free_mpo6(wg1, wu1, wd1, wg2, wu2, wd2)
          return 10i32
        }
        par for i in 0usize..bd {
          dh1[i] = dy[i] + dh1_g[i] + dh1_u[i]
        }
        if !(mpo_backward_adamw(wd1, s1, dh1, ds1, batch, lr, wd) >= 0.0f64) {
          free_mpo6(wg1, wu1, wd1, wg2, wu2, wd2)
          return 11i32
        }
        swiglu_backward_buf(g1, u1, ds1, dg1, du1, bd)
        if !(mpo_backward_adamw(wg1, x_in, dg1, dx_tmp, batch, lr, wd) >= 0.0f64) {
          free_mpo6(wg1, wu1, wd1, wg2, wu2, wd2)
          return 12i32
        }
        if !(mpo_backward_adamw(wu1, x_in, du1, dx_tmp, batch, lr, wd) >= 0.0f64) {
          free_mpo6(wg1, wu1, wd1, wg2, wu2, wd2)
          return 13i32
        }
      }
      let t1: u64 = now_ns()
      if step >= 32usize {
        step_ms[step - 32usize] = (t1 - t0) as f64 / 1000000.0f64
      }
    }
    sort_f64(step_ms, 48usize)
    let mse_drop: f64 = loss_start / (loss_end + 1e-18f64)
    print_str("=== Phase Native 2-Layer MpoSwiGLU (D=4096, chi=8, B=16) ===\n")
    print_str("mpo_params=")
    print_i64(total_mpo_params)
    print_str("loss_start=")
    print_f64(loss_start)
    print_str("loss_end=")
    print_f64(loss_end)
    print_str("mse_drop_x=")
    print_f64(mse_drop)
    print_str("step_p50_ms=")
    print_f64(step_ms[23])
    print_str("step_p95_ms=")
    print_f64(step_ms[45])
    if !(mse_drop >= 200.0f64) {
      free_mpo6(wg1, wu1, wd1, wg2, wu2, wd2)
      return 14i32
    }
  }
  let rf_a: i32 = mpo_free(wg1)
  let rf_b: i32 = mpo_free(wu1)
  let rf_c: i32 = mpo_free(wd1)
  let rf_d: i32 = mpo_free(wg2)
  let rf_e: i32 = mpo_free(wu2)
  let rf_f: i32 = mpo_free(wd2)
  if rf_a != 0i32 || rf_b != 0i32 || rf_c != 0i32 {
    return 15i32
  }
  if rf_d != 0i32 || rf_e != 0i32 || rf_f != 0i32 {
    return 16i32
  }
  if mpo_live_allocs() != 0i64 || mpo_live_bytes() != 0i64 {
    return 17i32
  }
  0i32
}
