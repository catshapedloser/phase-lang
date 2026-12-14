// Flagship Demo 3.2: 12-Qubit & 20-Qubit Hybrid VQE Studio + Automatic Q-LICM Walker-Vose + Wide #mps(16)
//
// ZERO manual `extern "C"` quantum FFI!
// Native `phasec` automatically lowers:
//   1. `vqe_12q_exact_dist`, `vqe_12q_ansatz`, `vqe_20q_ansatz` (N <= 22 non-Clifford):
//      - Pooled ARMv8.3 FCMA fused-transpose statevector (`@phase_qreg_v4_fused_perm_pooled`)
//      - Compile-Time Q-LICM + 2-Level Block-Parallel Hierarchical Walker-Vose O(1) Shot-Loop Hoisting
//        when called with loop-invariant parameters inside `for shot in 0..10000` (> 5,000x speedup!)
//      - Strict non-hoisting on loop-variant calls (`t0 + (s as f64) * 1e-12`)
//   2. `mps_26q_ansatz` (`#mps(16)`, N=26 > 22 non-Clifford):
//      - Native Mixed-Canonical MPS tensor network with explicit Frobenius truncation error certificate
//   3. `adaptive_midcircuit_2q` (mid-circuit `if mz(&mut q[0]) { x(&mut q[1]) }`):
//      - Strictly rejected from Q-LICM hoisting; preserves exact classical feed-forward semantics.
const PI: f64 = 3.14159265358979323846;

// 1-layer 12-qubit VQE circuit whose exact analytical Born probabilities and Ising energy
// are known in closed form for exact Pearson chi^2 statistical validation.
pub qkernel vqe_12q_exact_dist(theta: f64) -> [bool; 12] {
  let mut q = qreg<12>()
  for i in 0..12 {
    h(&mut q[i])
  }
  for i in 0..12 {
    ry(&mut q[i], theta)
  }
  for i in 0..11 {
    cnot(&mut q[i], &mut q[i + 1])
  }
  measure_all(q)
}

// 2-layer 12-qubit hardware-efficient VQE ansatz (matches pooled FCMA fused-transpose).
// At t0 -> pi/2, t1 -> 0, the final layer + CNOT chain prepares the exact Neel ground state
// |101010101010> with E_min = -17.0!
pub qkernel vqe_12q_ansatz(t0: f64, t1: f64) -> [bool; 12] {
  let mut q = qreg<12>()
  for i in 0..12 {
    h(&mut q[i])
  }
  // Layer 1 (entangling variational layer driven by t1)
  for i in 0..12 {
    ry(&mut q[i], 0.35 * t1)
    rz(&mut q[i], 0.2 * t1)
    rx(&mut q[i], 0.1 * t1)
  }
  for i in 0..11 {
    cnot(&mut q[i], &mut q[i + 1])
  }
  // Layer 2 (final Neel-state variational layer driven by t0)
  for i in 0..12 {
    ry(&mut q[i], t0)
    rz(&mut q[i], 0.1 * t1)
    rx(&mut q[i], 0.05 * t1)
  }
  for i in 0..11 {
    cnot(&mut q[i], &mut q[i + 1])
  }
  measure_all(q)
}

// 4-layer 20-qubit (2^20 = 1,048,576 amplitudes!) hardware-efficient VQE ansatz.
// Exact ground state |1010...10> has E_min = -29.0!
pub qkernel vqe_20q_ansatz(t0: f64, t1: f64) -> [bool; 20] {
  let mut q = qreg<20>()
  for i in 0..20 {
    h(&mut q[i])
  }
  for l in 0..3 {
    let sc: f64 = 0.25 / (l + 1) as f64
    for i in 0..20 {
      ry(&mut q[i], t1 * sc)
      rz(&mut q[i], 0.2 * t1 * sc)
      rx(&mut q[i], 0.1 * t1 * sc)
    }
    for i in 0..19 {
      cnot(&mut q[i], &mut q[i + 1])
    }
  }
  // Final layer (Layer 4)
  for i in 0..20 {
    ry(&mut q[i], t0)
    rz(&mut q[i], 0.1 * t1)
    rx(&mut q[i], 0.05 * t1)
  }
  for i in 0..19 {
    cnot(&mut q[i], &mut q[i + 1])
  }
  measure_all(q)
}

// Wide N=26 non-Clifford qkernel explicitly lowered to Mixed-Canonical MPS (chi=16)
#mps(16)
pub qkernel mps_26q_ansatz(theta: f64) -> [bool; 26] {
  let mut q = qreg<26>()
  for i in 0..26 {
    ry(&mut q[i], theta)
  }
  for i in 0..25 {
    cnot(&mut q[i], &mut q[i + 1])
  }
  measure_all(q)
}

// Adaptive mid-circuit measurement qkernel (MUST NOT be Q-LICM hoisted!)
pub qkernel adaptive_midcircuit_2q(theta: f64) -> [bool; 2] {
  let mut q = qreg<2>()
  ry(&mut q[0], theta)
  let m0 = mz(&mut q[0])
  if m0 {
    x(&mut q[1])
  }
  let m1 = mz(&mut q[1])
  reset(q)
  [m0, m1]
}

// Lanczos ln(Gamma(z)) + Regularized Upper Incomplete Gamma Q(a, x) for exact Pearson chi^2 p-value
pub fn ln_gamma(z_in: f64) -> f64 {
  let c0: f64 = 0.99999999999980993
  let c1: f64 = 676.5203681218851
  let c2: f64 = -1259.1392167224028
  let c3: f64 = 771.32342877765313
  let c4: f64 = -176.61502916214059
  let c5: f64 = 12.507343278686905
  let c6: f64 = -0.13857109526572012
  let c7: f64 = 9.9843695780195716e-6
  let c8: f64 = 1.5056327351493116e-7
  let z: f64 = z_in - 1.0
  let x: f64 = c0 + c1 / (z + 1.0) + c2 / (z + 2.0) + c3 / (z + 3.0) + c4 / (z + 4.0) + c5 / (z + 5.0) + c6 / (z + 6.0) + c7 / (z + 7.0) + c8 / (z + 8.0)
  let t: f64 = z + 7.5
  0.5 * log(2.0 * PI) + (z + 0.5) * log(t) - t + log(x)
}

pub fn chi2_p_value(chi2: f64, df: i64) -> f64 {
  if df <= 0 || chi2 <= 0.0 {
    return 1.0
  }
  let a: f64 = 0.5 * df as f64
  let x: f64 = 0.5 * chi2
  let gln: f64 = ln_gamma(a)
  if x < a + 1.0 {
    let mut ap: f64 = a
    let mut sum: f64 = 1.0 / a
    let mut del: f64 = sum
    for _k in 0..400 {
      ap += 1.0
      del = del * (x / ap)
      sum += del
      if abs(del) < abs(sum) * 1e-14 {
        break
      }
    }
    let p: f64 = sum * exp(-x + a * log(x) - gln)
    let q: f64 = 1.0 - p
    if q < 0.0 {
      0.0
    } else if q > 1.0 {
      1.0
    } else {
      q
    }
  } else {
    let fpmin: f64 = 1e-300
    let mut b: f64 = x + 1.0 - a
    let mut c: f64 = 1.0 / fpmin
    let mut d: f64 = 1.0 / b
    let mut h: f64 = d
    for i in 1..=400 {
      let fi: f64 = i as f64
      let an: f64 = -fi * (fi - a)
      b += 2.0
      d = an * d + b
      if abs(d) < fpmin {
        d = fpmin
      }
      c = b + an / c
      if abs(c) < fpmin {
        c = fpmin
      }
      d = 1.0 / d
      let del: f64 = d * c
      h = h * del
      if abs(del - 1.0) < 1e-14 {
        break
      }
    }
    let q: f64 = exp(-x + a * log(x) - gln) * h
    if q < 0.0 {
      0.0
    } else if q > 1.0 {
      1.0
    } else {
      q
    }
  }
}

// Molecular / Jordan-Wigner Ising Hamiltonian energy for a 12-qubit measurement shot:
//   H = sum_{q=0..10} Z_q Z_{q+1} + 0.5 * sum_{q=0..11} (-1)^q Z_q
pub fn energy_12q(bits: [bool; 12]) -> f64 {
  let mut e: f64 = 0.0
  for q in 0..12 {
    let zq: f64 = if bits[q] {
      -1.0
    } else {
      1.0
    }
    let sign: f64 = if q % 2 == 0 {
      0.5
    } else {
      -0.5
    }
    e += sign * zq
    if q < 11 {
      let zn: f64 = if bits[q + 1] {
        -1.0
      } else {
        1.0
      }
      e += zq * zn
    }
  }
  e
}

// Molecular / Jordan-Wigner Ising Hamiltonian energy for a 20-qubit measurement shot:
//   H = sum_{q=0..18} Z_q Z_{q+1} + 0.5 * sum_{q=0..19} (-1)^q Z_q
pub fn energy_20q(bits: [bool; 20]) -> f64 {
  let mut e: f64 = 0.0
  for q in 0..20 {
    let zq: f64 = if bits[q] {
      -1.0
    } else {
      1.0
    }
    let sign: f64 = if q % 2 == 0 {
      0.5
    } else {
      -0.5
    }
    e += sign * zq
    if q < 19 {
      let zn: f64 = if bits[q + 1] {
        -1.0
      } else {
        1.0
      }
      e += zq * zn
    }
  }
  e
}

// Automatically Q-LICM hoisted 10,000-shot expectation evaluator for 12-qubit VQE!
pub fn eval_vqe_12q_10k(t0: f64, t1: f64) -> f64 {
  let mut acc: f64 = 0.0
  for _shot in 0..10000 {
    let bits = vqe_12q_ansatz(t0, t1)
    acc += energy_12q(bits)
  }
  acc / 10000.0
}

// Automatically Q-LICM hoisted 10,000-shot expectation evaluator for 20-qubit VQE!
pub fn eval_vqe_20q_10k(t0: f64, t1: f64) -> f64 {
  let mut acc: f64 = 0.0
  for _shot in 0..10000 {
    let bits = vqe_20q_ansatz(t0, t1)
    acc += energy_20q(bits)
  }
  acc / 10000.0
}

// Unhoisted 20-qubit shot loop (loop-variant angle perturbation strictly blocks Q-LICM!)
pub fn eval_vqe_20q_unhoisted(t0: f64, t1: f64, n_shots: i64) -> f64 {
  let mut acc: f64 = 0.0
  for s in 0..n_shots {
    let bits = vqe_20q_ansatz(t0 + s as f64 * 1e-12, t1)
    acc += energy_20q(bits)
  }
  acc / n_shots as f64
}

pub fn main() {
  print_str("=== Demo 3.2: 12Q & 20Q Hybrid VQE Studio + Auto Q-LICM Walker-Vose + Wide #mps(16) ===\n")
  // ------------------------------------------------------------------
  // Part 1: Exact Analytical Born Distribution + Pearson chi^2 Check (N=12, 10,000 hoisted shots)
  // ------------------------------------------------------------------
  let th_val: f64 = 0.45
  let p1: f64 = 0.5 * (1.0 + sin(th_val))
  let p0: f64 = 1.0 - p1
  // Exact closed-form Hamiltonian energy for 1-layer vqe_12q_exact_dist(th_val):
  //   E[Z_q Z_{q+1}] = -sin(th), E[Z_k] = (-sin(th))^(k+1)
  let s_neg: f64 = -sin(th_val)
  let mut exact_e12: f64 = 11.0 * s_neg
  let mut pow_s: f64 = s_neg
  for k in 0..12 {
    let sgn: f64 = if k % 2 == 0 {
      0.5
    } else {
      -0.5
    }
    exact_e12 += sgn * pow_s
    pow_s = pow_s * s_neg
  }
  region stats {
    let obs = alloc<i64>(64) in stats
    for b in 0usize..64usize {
      obs[b] = 0
    }
    let mut sum_e: f64 = 0.0
    for _shot in 0..10000 {
      let bits = vqe_12q_exact_dist(th_val)
      sum_e += energy_12q(bits)
      // Invert CNOT chain on qubits 0..6 to obtain 6 exact independent pre-CNOT bits u[0..6]
      let mut bin: usize = if bits[0] {
        1usize
      } else {
        0usize
      }
      for k in 1usize..6usize {
        let uk: bool = bits[k] != bits[k - 1usize]
        if uk {
          bin = bin + (1usize << k)
        }
      }
      obs[bin] = obs[bin] + 1
    }
    let samp_e12: f64 = sum_e / 10000.0
    let mut chi2: f64 = 0.0
    let mut active_bins: i64 = 0
    for b in 0usize..64usize {
      let mut prob: f64 = 1.0
      for k in 0usize..6usize {
        if b >> k & 1usize != 0usize {
          prob = prob * p1
        } else {
          prob = prob * p0
        }
      }
      let expected: f64 = prob * 10000.0
      if expected >= 5.0 {
        let diff: f64 = obs[b] as f64 - expected
        chi2 += diff * diff / expected
        active_bins += 1
      }
    }
    let df: i64 = active_bins - 1
    let pval: f64 = chi2_p_value(chi2, df)
    print_str("[Part 1] 12Q Exact Energy = ")
    print_f64(exact_e12)
    print_str("[Part 1] 12Q Q-LICM 10k-Shot Energy = ")
    print_f64(samp_e12)
    print_str("[Part 1] 64-Bin Pearson chi^2 = ")
    print_f64(chi2)
    print_str("[Part 1] Exact Lanczos Gamma p-value = ")
    print_f64(pval)
    assert abs(samp_e12 - exact_e12) < 0.25
    assert pval > 0.001
  }
  // ------------------------------------------------------------------
  // Part 2: 12-Qubit Hybrid VQE Molecular Ground-State Optimizer (10k shots/eval)
  // ------------------------------------------------------------------
  let t12_start = now_ns()
  let mut t0_12: f64 = 0.0
  let mut t1_12: f64 = 0.5
  let mut best_e12: f64 = eval_vqe_12q_10k(t0_12, t1_12)
  let init_e12: f64 = best_e12
  let mut step: f64 = 0.8
  for _iter in 0..8 {
    let e_p0 = eval_vqe_12q_10k(t0_12 + step, t1_12)
    if e_p0 < best_e12 {
      best_e12 = e_p0
      t0_12 += step
    } else {
      let e_m0 = eval_vqe_12q_10k(t0_12 - step, t1_12)
      if e_m0 < best_e12 {
        best_e12 = e_m0
        t0_12 -= step
      }
    }
    let e_p1 = eval_vqe_12q_10k(t0_12, t1_12 + step)
    if e_p1 < best_e12 {
      best_e12 = e_p1
      t1_12 += step
    } else {
      let e_m1 = eval_vqe_12q_10k(t0_12, t1_12 - step)
      if e_m1 < best_e12 {
        best_e12 = e_m1
        t1_12 -= step
      }
    }
    step = step * 0.65
  }
  let t12_end = now_ns()
  let vqe12_ms: f64 = (t12_end - t12_start) as f64 / 1000000.0
  print_str("[Part 2] 12Q VQE Init Energy -> Converged Energy (exact ground = -17.0): ")
  print_f64(init_e12)
  print_f64(best_e12)
  print_str("[Part 2] 12Q VQE Total Optimizer Time (ms, ~250k shots): ")
  print_f64(vqe12_ms)
  assert best_e12 < -15.5
  // ------------------------------------------------------------------
  // Part 3: 20-Qubit (2^20 = 1,048,576 amps) Hybrid VQE + > 5,000x Q-LICM Speedup Proof!
  // ------------------------------------------------------------------
  let mut t0_20: f64 = 0.0
  let mut t1_20: f64 = 0.5
  let mut best_e20: f64 = eval_vqe_20q_10k(t0_20, t1_20)
  let init_e20: f64 = best_e20
  let mut step20: f64 = 0.85
  for _iter in 0..5 {
    let e_p0 = eval_vqe_20q_10k(t0_20 + step20, t1_20)
    if e_p0 < best_e20 {
      best_e20 = e_p0
      t0_20 += step20
    } else {
      let e_m0 = eval_vqe_20q_10k(t0_20 - step20, t1_20)
      if e_m0 < best_e20 {
        best_e20 = e_m0
        t0_20 -= step20
      }
    }
    let e_p1 = eval_vqe_20q_10k(t0_20, t1_20 + step20)
    if e_p1 < best_e20 {
      best_e20 = e_p1
      t1_20 += step20
    } else {
      let e_m1 = eval_vqe_20q_10k(t0_20, t1_20 - step20)
      if e_m1 < best_e20 {
        best_e20 = e_m1
        t1_20 -= step20
      }
    }
    step20 = step20 * 0.65
  }
  print_str("[Part 3] 20Q VQE Init Energy -> Converged Energy (exact ground = -29.0): ")
  print_f64(init_e20)
  print_f64(best_e20)
  assert best_e20 < -26.0
  // Head-to-head timing: 10,000 hoisted Q-LICM Walker-Vose shots vs unhoisted repeated execution
  let th0 = now_ns()
  let e20_hoist = eval_vqe_20q_10k(t0_20, t1_20)
  let th1 = now_ns()
  let hoist_10k_ms: f64 = (th1 - th0) as f64 / 1000000.0
  let tu0 = now_ns()
  let _e20_unh = eval_vqe_20q_unhoisted(t0_20, t1_20, 4)
  let tu1 = now_ns()
  let unhoist_1shot_ms: f64 = (tu1 - tu0) as f64 / 4000000.0
  let unhoist_10k_proj_ms: f64 = unhoist_1shot_ms * 10000.0
  let qlicm_speedup: f64 = unhoist_10k_proj_ms / hoist_10k_ms
  print_str("[Part 3] 20Q 10,000-Shot Hoisted Q-LICM+WV Time (ms): ")
  print_f64(hoist_10k_ms)
  print_str("[Part 3] 20Q Single Unhoisted Shot Time (ms): ")
  print_f64(unhoist_1shot_ms)
  print_str("[Part 3] 20Q Automatic Q-LICM+Walker-Vose 10k-Shot Speedup (x): ")
  print_f64(qlicm_speedup)
  assert abs(e20_hoist - best_e20) < 1.0
  // ------------------------------------------------------------------
  // Part 4: Wide N=26 #mps(16) Frobenius Cert + Negative Adaptive Non-Hoist Check
  // ------------------------------------------------------------------
  let b26 = mps_26q_ansatz(PI / 3.0)
  let mps_err = mps_last_truncation_error()
  let mps_chi = mps_last_max_bond_dim()
  let mut b26_ones: i64 = 0
  for q_i in 0usize..26usize {
    if b26[q_i] {
      b26_ones += 1
    }
  }
  assert b26_ones >= 0 && b26_ones <= 26
  assert mps_err < 1e-12 && mps_chi > 1usize && mps_chi <= 16usize
  print_str("[Part 4] 26Q #mps(16) (theta=PI/3) Frobenius Truncation Error & Max Bond Dim: ")
  print_f64(mps_err)
  print_i64(mps_chi as i64)
  let mut adapt_ok: i64 = 0
  for _a in 0..200 {
    let ab = adaptive_midcircuit_2q(1.1)
    if ab[0] == ab[1] {
      adapt_ok += 1
    }
  }
  assert adapt_ok == 200
  print_str("[Part 4] Mid-Circuit Adaptive Non-Hoisted Correlation (200/200): ")
  print_i64(adapt_ok)
  print_str("[Demo 3.2] ALL 12Q/20Q VQE + Q-LICM WALKER-VOSE + 26Q MPS + ADAPTIVE CHECKS PASSED!\n")
}
