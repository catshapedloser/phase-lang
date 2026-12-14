// Bench 4.1 Oracle (N=16, chi=16, 4-layer brick-wall): verifies MPS vs exact dense statevector (< 1e-12)
pub fn main() {
  let n: usize = 16
  let chi: usize = 16
  let n_amps: usize = 65536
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
  assert abs(norm2 - 1.0) < 1e-10
  assert terr < 1e-11

  region r {
    let mps_dense = alloc<f64>(2usize * n_amps) in r
    let rc = state.to_dense(&mps_dense[0] as *mut f64, n_amps)
    assert rc == 0i32

    let ref_re = alloc<f64>(n_amps) in r
    let ref_im = alloc<f64>(n_amps) in r
    for i in 0usize..n_amps {
      ref_re[i] = 0.0
      ref_im[i] = 0.0
    }
    ref_re[0] = 1.0

    for q in 0usize..n {
      let step: usize = 1usize << q
      let stride: usize = step << 1usize
      let mut base: usize = 0usize
      while base < n_amps {
        for off in 0usize..step {
          let i0 = base + off
          let i1 = base + off + step
          let r0 = ref_re[i0]; let j0 = ref_im[i0]
          let r1 = ref_re[i1]; let j1 = ref_im[i1]
          ref_re[i0] = s2 * (r0 + r1)
          ref_im[i0] = s2 * (j0 + j1)
          ref_re[i1] = s2 * (r0 - r1)
          ref_im[i1] = s2 * (j0 - j1)
        }
        base += stride
      }
    }

    for layer in 0usize..4usize {
      for q in 0usize..n {
        let thy = 0.31 * ((q + 1usize) as f64) + 0.17 * (layer as f64)
        let thz = -0.23 * ((q + 1usize) as f64) + 0.11 * (layer as f64)
        let cy = cos(0.5 * thy); let sy = sin(0.5 * thy)
        let cz = cos(0.5 * thz); let sz = sin(0.5 * thz)
        let step: usize = 1usize << q
        let stride: usize = step << 1usize
        let mut base: usize = 0usize
        while base < n_amps {
          for off in 0usize..step {
            let i0 = base + off
            let i1 = base + off + step
            let r0 = ref_re[i0]; let j0 = ref_im[i0]
            let r1 = ref_re[i1]; let j1 = ref_im[i1]
            let yr0 = cy * r0 - sy * r1
            let yj0 = cy * j0 - sy * j1
            let yr1 = sy * r0 + cy * r1
            let yj1 = sy * j0 + cy * j1
            ref_re[i0] = cz * yr0 + sz * yj0
            ref_im[i0] = cz * yj0 - sz * yr0
            ref_re[i1] = cz * yr1 - sz * yj1
            ref_im[i1] = cz * yj1 + sz * yr1
          }
          base += stride
        }
      }
      let mut q = layer % 2usize
      while q + 1usize < n {
        let cm: usize = 1usize << q
        let tm: usize = 1usize << (q + 1usize)
        for i in 0usize..n_amps {
          if (i & cm) != 0usize && (i & tm) == 0usize {
            let j = i | tm
            let tr = ref_re[i]; let ti = ref_im[i]
            ref_re[i] = ref_re[j]; ref_im[i] = ref_im[j]
            ref_re[j] = tr; ref_im[j] = ti
          }
        }
        q += 2usize
      }
    }

    let mut max_err: f64 = 0.0
    for i in 0usize..n_amps {
      let dr = mps_dense[2usize * i] - ref_re[i]
      let di = mps_dense[2usize * i + 1usize] - ref_im[i]
      let err = sqrt(dr * dr + di * di)
      if err > max_err { max_err = err }
    }
    assert max_err < 1e-12
    print_f64(max_err)
    print_f64(zz)
  }
}
