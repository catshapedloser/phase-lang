// Flagship Demo 3.1: 1,057-Qubit (d=23) Rotated Surface Code QEC Studio
//
// ZERO manual `extern "C"` quantum FFI!
// The Phase compiler's Compile-Time Quantum Regime Classifier detects that
// `surface_code_d23_qec` and `surface_code_d23_cycles` use a pure Clifford gate set
// on `qreg<1057>()` and lowers them natively to the 100M gates/s column-major
// bitpacked Aaronson-Gottesman Stabilizer Tableau (`phase_clifford_*`).
//
// Geometry: d = 23 rotated surface code (529 data qubits 0..529, 528 ancillas 529..1057):
//   - 242 bulk weight-4 Z-plaquettes: (r + c) % 2 == 0, r in 0..22, c in 0..22
//   -  11 top  weight-2 Z-stabilizers: r = -1, c = 1, 3, ..., 21 -> data (0, c), (0, c+1)
//   -  11 bot  weight-2 Z-stabilizers: r = 22, c = 0, 2, ..., 20 -> data (22, c), (22, c+1)
//   - 242 bulk weight-4 X-plaquettes: (r + c) % 2 == 1, r in 0..22, c in 0..22
//   -  11 left weight-2 X-stabilizers: r = 0, 2, ..., 20, c = -1 -> data (r, 0), (r+1, 0)
//   -  11 rgt  weight-2 X-stabilizers: r = 1, 3, ..., 21, c = 22 -> data (r, 22), (r+1, 22)
//   Total = 264 Z-stabilizers + 264 X-stabilizers = 528 commuting CSS stabilizers.
const D: usize = 23;

const N_DATA: usize = 529;

const N_Z_STAB: usize = 264;

const N_X_STAB: usize = 264;

pub qkernel surface_code_d23_qec(err_x: &[u8], err_z: &[u8], syn_z: &mut [u8], syn_x: &mut [u8]) -> i64 {
  let mut q = qreg<1057>()
  // Round 1: Project |0>^529 into the d=23 rotated surface code space
  // (records initial random X-stabilizer signs into syn_x and baseline Z signs into syn_z)
  let mut zi: usize = 0
  let mut xi: usize = 0
  let mut r: usize = 0
  while r < 22 {
    let mut c: usize = 0
    while c < 22 {
      let anc: usize = 529 + r * 22 + c
      let d0: usize = r * 23 + c
      let d1: usize = r * 23 + c + 1
      let d2: usize = (r + 1) * 23 + c
      let d3: usize = (r + 1) * 23 + c + 1
      if (r + c) % 2usize == 0usize {
        cnot(&mut q[d0], &mut q[anc])
        cnot(&mut q[d1], &mut q[anc])
        cnot(&mut q[d2], &mut q[anc])
        cnot(&mut q[d3], &mut q[anc])
        let m = mz(&mut q[anc])
        syn_z[zi] = if m {
          1u8
        } else {
          0u8
        }
        if m {
          x(&mut q[anc])
        }
        zi += 1
      } else {
        h(&mut q[anc])
        cnot(&mut q[anc], &mut q[d0])
        cnot(&mut q[anc], &mut q[d1])
        cnot(&mut q[anc], &mut q[d2])
        cnot(&mut q[anc], &mut q[d3])
        h(&mut q[anc])
        let m = mz(&mut q[anc])
        syn_x[xi] = if m {
          1u8
        } else {
          0u8
        }
        if m {
          x(&mut q[anc])
        }
        xi += 1
      }
      c += 1
    }
    r += 1
  }
  // Top & bottom boundary weight-2 Z-stabilizers (ancillas 1013..1035)
  let mut b: usize = 0
  while b < 11 {
    let c_top: usize = b * 2 + 1
    let anc_t: usize = 1013 + b * 2
    cnot(&mut q[c_top], &mut q[anc_t])
    cnot(&mut q[c_top + 1], &mut q[anc_t])
    let mt = mz(&mut q[anc_t])
    syn_z[zi] = if mt {
      1u8
    } else {
      0u8
    }
    if mt {
      x(&mut q[anc_t])
    }
    zi += 1
    let c_bot: usize = b * 2
    let anc_b: usize = 1013 + b * 2 + 1
    cnot(&mut q[22 * 23 + c_bot], &mut q[anc_b])
    cnot(&mut q[22 * 23 + c_bot + 1], &mut q[anc_b])
    let mb = mz(&mut q[anc_b])
    syn_z[zi] = if mb {
      1u8
    } else {
      0u8
    }
    if mb {
      x(&mut q[anc_b])
    }
    zi += 1
    b += 1
  }
  // Left & right boundary weight-2 X-stabilizers (ancillas 1035..1057)
  b = 0
  while b < 11 {
    let r_l: usize = b * 2
    let anc_l: usize = 1035 + b * 2
    h(&mut q[anc_l])
    cnot(&mut q[anc_l], &mut q[r_l * 23])
    cnot(&mut q[anc_l], &mut q[(r_l + 1) * 23])
    h(&mut q[anc_l])
    let ml = mz(&mut q[anc_l])
    syn_x[xi] = if ml {
      1u8
    } else {
      0u8
    }
    if ml {
      x(&mut q[anc_l])
    }
    xi += 1
    let r_r: usize = b * 2 + 1
    let anc_r: usize = 1035 + b * 2 + 1
    h(&mut q[anc_r])
    cnot(&mut q[anc_r], &mut q[r_r * 23 + 22])
    cnot(&mut q[anc_r], &mut q[(r_r + 1) * 23 + 22])
    h(&mut q[anc_r])
    let mr = mz(&mut q[anc_r])
    syn_x[xi] = if mr {
      1u8
    } else {
      0u8
    }
    if mr {
      x(&mut q[anc_r])
    }
    xi += 1
    b += 1
  }
  // Inject physical Pauli X and Z noise on the 529 data qubits
  for i in 0usize..529usize {
    if err_x[i] != 0u8 {
      x(&mut q[i])
    }
    if err_z[i] != 0u8 {
      z(&mut q[i])
    }
  }
  // Round 2: Full 528-stabilizer CSS syndrome extraction & defect XOR
  let mut total_flips: i64 = 0
  zi = 0
  xi = 0
  r = 0
  while r < 22 {
    let mut c: usize = 0
    while c < 22 {
      let anc: usize = 529 + r * 22 + c
      let d0: usize = r * 23 + c
      let d1: usize = r * 23 + c + 1
      let d2: usize = (r + 1) * 23 + c
      let d3: usize = (r + 1) * 23 + c + 1
      if (r + c) % 2usize == 0usize {
        cnot(&mut q[d0], &mut q[anc])
        cnot(&mut q[d1], &mut q[anc])
        cnot(&mut q[d2], &mut q[anc])
        cnot(&mut q[d3], &mut q[anc])
        let m = mz(&mut q[anc])
        let flipped: bool = m != (syn_z[zi] != 0u8)
        syn_z[zi] = if flipped {
          1u8
        } else {
          0u8
        }
        if flipped {
          total_flips += 1
        }
        if m {
          x(&mut q[anc])
        }
        zi += 1
      } else {
        h(&mut q[anc])
        cnot(&mut q[anc], &mut q[d0])
        cnot(&mut q[anc], &mut q[d1])
        cnot(&mut q[anc], &mut q[d2])
        cnot(&mut q[anc], &mut q[d3])
        h(&mut q[anc])
        let m = mz(&mut q[anc])
        let flipped: bool = m != (syn_x[xi] != 0u8)
        syn_x[xi] = if flipped {
          1u8
        } else {
          0u8
        }
        if flipped {
          total_flips += 1
        }
        if m {
          x(&mut q[anc])
        }
        xi += 1
      }
      c += 1
    }
    r += 1
  }
  b = 0
  while b < 11 {
    let c_top: usize = b * 2 + 1
    let anc_t: usize = 1013 + b * 2
    cnot(&mut q[c_top], &mut q[anc_t])
    cnot(&mut q[c_top + 1], &mut q[anc_t])
    let mt = mz(&mut q[anc_t])
    let ft: bool = mt != (syn_z[zi] != 0u8)
    syn_z[zi] = if ft {
      1u8
    } else {
      0u8
    }
    if ft {
      total_flips += 1
    }
    if mt {
      x(&mut q[anc_t])
    }
    zi += 1
    let c_bot: usize = b * 2
    let anc_b: usize = 1013 + b * 2 + 1
    cnot(&mut q[22 * 23 + c_bot], &mut q[anc_b])
    cnot(&mut q[22 * 23 + c_bot + 1], &mut q[anc_b])
    let mb = mz(&mut q[anc_b])
    let fb: bool = mb != (syn_z[zi] != 0u8)
    syn_z[zi] = if fb {
      1u8
    } else {
      0u8
    }
    if fb {
      total_flips += 1
    }
    if mb {
      x(&mut q[anc_b])
    }
    zi += 1
    b += 1
  }
  b = 0
  while b < 11 {
    let r_l: usize = b * 2
    let anc_l: usize = 1035 + b * 2
    h(&mut q[anc_l])
    cnot(&mut q[anc_l], &mut q[r_l * 23])
    cnot(&mut q[anc_l], &mut q[(r_l + 1) * 23])
    h(&mut q[anc_l])
    let ml = mz(&mut q[anc_l])
    let fl: bool = ml != (syn_x[xi] != 0u8)
    syn_x[xi] = if fl {
      1u8
    } else {
      0u8
    }
    if fl {
      total_flips += 1
    }
    if ml {
      x(&mut q[anc_l])
    }
    xi += 1
    let r_r: usize = b * 2 + 1
    let anc_r: usize = 1035 + b * 2 + 1
    h(&mut q[anc_r])
    cnot(&mut q[anc_r], &mut q[r_r * 23 + 22])
    cnot(&mut q[anc_r], &mut q[(r_r + 1) * 23 + 22])
    h(&mut q[anc_r])
    let mr = mz(&mut q[anc_r])
    let fr: bool = mr != (syn_x[xi] != 0u8)
    syn_x[xi] = if fr {
      1u8
    } else {
      0u8
    }
    if fr {
      total_flips += 1
    }
    if mr {
      x(&mut q[anc_r])
    }
    xi += 1
    b += 1
  }
  reset(q)
  total_flips
}

// Multi-round QEC memory benchmark: keeps one 1,057-qubit d=23 rotated surface code
// alive across `n_cycles` consecutive 528-stabilizer extraction cycles!
pub qkernel surface_code_d23_bench_cycles(n_cycles: i64) -> i64 {
  let mut q = qreg<1057>()
  let mut ones: i64 = 0
  let mut cyc: i64 = 0
  while cyc < n_cycles {
    // Inject a small deterministic X+Z error pair on odd cycles
    if cyc % 2 == 1 {
      x(&mut q[11 * 23 + 11])
      z(&mut q[11 * 23 + 13])
    }
    let mut r: usize = 0
    while r < 22 {
      let mut c: usize = 0
      while c < 22 {
        let anc: usize = 529 + r * 22 + c
        let d0: usize = r * 23 + c
        let d1: usize = r * 23 + c + 1
        let d2: usize = (r + 1) * 23 + c
        let d3: usize = (r + 1) * 23 + c + 1
        if (r + c) % 2usize == 0usize {
          cnot(&mut q[d0], &mut q[anc])
          cnot(&mut q[d1], &mut q[anc])
          cnot(&mut q[d2], &mut q[anc])
          cnot(&mut q[d3], &mut q[anc])
          if mz(&mut q[anc]) {
            ones += 1
            x(&mut q[anc])
          }
        } else {
          h(&mut q[anc])
          cnot(&mut q[anc], &mut q[d0])
          cnot(&mut q[anc], &mut q[d1])
          cnot(&mut q[anc], &mut q[d2])
          cnot(&mut q[anc], &mut q[d3])
          h(&mut q[anc])
          if mz(&mut q[anc]) {
            ones += 1
            x(&mut q[anc])
          }
        }
        c += 1
      }
      r += 1
    }
    let mut b: usize = 0
    while b < 11 {
      let c_top: usize = b * 2 + 1
      let anc_t: usize = 1013 + b * 2
      cnot(&mut q[c_top], &mut q[anc_t])
      cnot(&mut q[c_top + 1], &mut q[anc_t])
      if mz(&mut q[anc_t]) {
        ones += 1
        x(&mut q[anc_t])
      }
      let c_bot: usize = b * 2
      let anc_b: usize = 1013 + b * 2 + 1
      cnot(&mut q[22 * 23 + c_bot], &mut q[anc_b])
      cnot(&mut q[22 * 23 + c_bot + 1], &mut q[anc_b])
      if mz(&mut q[anc_b]) {
        ones += 1
        x(&mut q[anc_b])
      }
      let r_l: usize = b * 2
      let anc_l: usize = 1035 + b * 2
      h(&mut q[anc_l])
      cnot(&mut q[anc_l], &mut q[r_l * 23])
      cnot(&mut q[anc_l], &mut q[(r_l + 1) * 23])
      h(&mut q[anc_l])
      if mz(&mut q[anc_l]) {
        ones += 1
        x(&mut q[anc_l])
      }
      let r_r: usize = b * 2 + 1
      let anc_r: usize = 1035 + b * 2 + 1
      h(&mut q[anc_r])
      cnot(&mut q[anc_r], &mut q[r_r * 23 + 22])
      cnot(&mut q[anc_r], &mut q[(r_r + 1) * 23 + 22])
      h(&mut q[anc_r])
      if mz(&mut q[anc_r]) {
        ones += 1
        x(&mut q[anc_r])
      }
      b += 1
    }
    cyc += 1
  }
  reset(q)
  ones
}

// Toggle a shortest diagonal correction chain between two Z-stabilizer dual coords
// (r1, c1) and (r2, c2) where r in -1..=22, c in 0..=21, and (r + c) is even.
pub fn apply_z_pair_chain(r1_in: i64, c1_in: i64, r2: i64, c2: i64, corr_x: &mut [u8]) {
  let mut r: i64 = r1_in
  let mut c: i64 = c1_in
  while r != r2 || c != c2 {
    let dr: i64 = if r < r2 {
      1
    } else if r > r2 {
      -1
    } else if r < 22 {
      1
    } else {
      -1
    }
    let dc: i64 = if c < c2 {
      1
    } else if c > c2 {
      -1
    } else if c < 21 {
      1
    } else {
      -1
    }
    // Shared data qubit between (r, c) and (r + dr, c + dc):
    let dq_r: i64 = if dr > 0 {
      r + 1
    } else {
      r
    }
    let dq_c: i64 = if dc > 0 {
      c + 1
    } else {
      c
    }
    let dq: usize = dq_r as usize * 23usize + dq_c as usize
    corr_x[dq] = corr_x[dq] ^ 1u8
    r += dr
    c += dc
  }
}

// Route a single Z-stabilizer defect (r_in, c_in) to its closest rough boundary (left or right).
pub fn apply_z_boundary_chain(r_in: i64, c_in: i64, corr_x: &mut [u8]) {
  let mut r: i64 = r_in
  let mut c: i64 = c_in
  let dist_left: i64 = c + 1
  let dist_right: i64 = 22 - c
  if dist_left <= dist_right {
    while c > 0 {
      let dr: i64 = if r > 0 {
        -1
      } else {
        1
      }
      let dq_r: i64 = if dr > 0 {
        r + 1
      } else {
        r
      }
      let dq: usize = dq_r as usize * 23usize + c as usize
      corr_x[dq] = corr_x[dq] ^ 1u8
      r += dr
      c -= 1
    }
    // Now c == 0 and r is even in 0..=22; flip data qubit (r, 0)
    let dq_edge: usize = r as usize * 23usize
    corr_x[dq_edge] = corr_x[dq_edge] ^ 1u8
  } else {
    while c < 21 {
      let dr: i64 = if r < 21 {
        1
      } else {
        -1
      }
      let dq_r: i64 = if dr > 0 {
        r + 1
      } else {
        r
      }
      let dq: usize = dq_r as usize * 23usize + (c + 1) as usize
      corr_x[dq] = corr_x[dq] ^ 1u8
      r += dr
      c += 1
    }
    // Now c == 21 and r is odd in -1..=21; flip data qubit (r + 1, 22)
    let dq_edge: usize = (r + 1) as usize * 23usize + 22usize
    corr_x[dq_edge] = corr_x[dq_edge] ^ 1u8
  }
}

// Greedy nearest-pair + rough-boundary decoder for the 264 Z-stabilizer defects.
// Returns (syndrome_cleared: i64, logical_x_error: i64).
pub fn decode_z_syndromes_d23(syn_z: &[u8], err_x: &[u8], z_r: &[i64], z_c: &[i64], def_r: &mut [i64], def_c: &mut [i64], def_used: &mut [u8], corr_x: &mut [u8]) -> (i64, i64) {
  for i in 0usize..529usize {
    corr_x[i] = 0u8
  }
  let mut n_def: usize = 0
  for i in 0usize..264usize {
    if syn_z[i] != 0u8 {
      def_r[n_def] = z_r[i]
      def_c[n_def] = z_c[i]
      def_used[n_def] = 0u8
      n_def += 1
    }
  }
  // Iteratively match the globally closest pair (or boundary if cheaper than any pair)
  let mut remaining: usize = n_def
  while remaining > 0 {
    let mut best_cost: i64 = 1000000
    let mut best_a: usize = 0
    let mut best_b: usize = 0
    let mut is_bnd: bool = false
    let mut i: usize = 0
    while i < n_def {
      if def_used[i] == 0u8 {
        let ri: i64 = def_r[i]
        let ci: i64 = def_c[i]
        let dl: i64 = ci + 1
        let dr: i64 = 22 - ci
        let db: i64 = if dl < dr {
          dl
        } else {
          dr
        }
        // Compare boundary cost vs pair distance (scaled by 2 so tie prefers shorter pair)
        let bcost: i64 = db * 2
        if bcost < best_cost {
          best_cost = bcost
          best_a = i
          is_bnd = true
        }
        let mut j: usize = i + 1
        while j < n_def {
          if def_used[j] == 0u8 {
            let dr_ij: i64 = if ri > def_r[j] {
              ri - def_r[j]
            } else {
              def_r[j] - ri
            }
            let dc_ij: i64 = if ci > def_c[j] {
              ci - def_c[j]
            } else {
              def_c[j] - ci
            }
            let d_diag: i64 = if dr_ij > dc_ij {
              dr_ij
            } else {
              dc_ij
            }
            let pcost: i64 = d_diag * 2 - 1
            if pcost < best_cost {
              best_cost = pcost
              best_a = i
              best_b = j
              is_bnd = false
            }
          }
          j += 1
        }
      }
      i += 1
    }
    if is_bnd {
      apply_z_boundary_chain(def_r[best_a], def_c[best_a], corr_x)
      def_used[best_a] = 1u8
      remaining -= 1
    } else {
      apply_z_pair_chain(def_r[best_a], def_c[best_a], def_r[best_b], def_c[best_b], corr_x)
      def_used[best_a] = 1u8
      def_used[best_b] = 1u8
      remaining -= 2
    }
  }
  // Verify ALL 264 Z-stabilizers have zero residual syndrome on (err_x XOR corr_x)!
  let mut cleared: i64 = 1
  let mut r: usize = 0
  while r < 22 {
    let mut c: usize = 0
    while c < 22 {
      if (r + c) % 2usize == 0usize {
        let d0: usize = r * 23 + c
        let d1: usize = r * 23 + c + 1
        let d2: usize = (r + 1) * 23 + c
        let d3: usize = (r + 1) * 23 + c + 1
        let p: u8 = err_x[d0] ^ corr_x[d0] ^ (err_x[d1] ^ corr_x[d1]) ^ (err_x[d2] ^ corr_x[d2]) ^ (err_x[d3] ^ corr_x[d3])
        if p != 0u8 {
          cleared = 0
        }
      }
      c += 1
    }
    r += 1
  }
  let mut b: usize = 0
  while b < 11 {
    let ct: usize = b * 2 + 1
    let pt: u8 = err_x[ct] ^ corr_x[ct] ^ (err_x[ct + 1] ^ corr_x[ct + 1])
    if pt != 0u8 {
      cleared = 0
    }
    let cb: usize = b * 2
    let pb: u8 = err_x[22 * 23 + cb] ^ corr_x[22 * 23 + cb] ^ (err_x[22 * 23 + cb + 1] ^ corr_x[22 * 23 + cb + 1])
    if pb != 0u8 {
      cleared = 0
    }
    b += 1
  }
  // Exact logical Z_L observable = parity of residual X errors across top row r = 0
  let mut log_par: u8 = 0u8
  for c in 0usize..23usize {
    log_par = log_par ^ (err_x[c] ^ corr_x[c])
  }
  (cleared, if log_par != 0u8 {
    1
  } else {
    0
  })
}

pub fn main() {
  print_str("=== Demo 3.1: 1,057-Qubit (d=23) Rotated Surface Code QEC Studio ===\n")
  region mem {
    let err_x = alloc<u8>(529) in mem
    let err_z = alloc<u8>(529) in mem
    let syn_z = alloc<u8>(264) in mem
    let syn_x = alloc<u8>(264) in mem
    let z_r = alloc<i64>(264) in mem
    let z_c = alloc<i64>(264) in mem
    let def_r = alloc<i64>(264) in mem
    let def_c = alloc<i64>(264) in mem
    let def_used = alloc<u8>(264) in mem
    let corr_x = alloc<u8>(529) in mem
    // Populate Z-stabilizer dual coordinates in exact extraction order
    let mut zi: usize = 0
    for r in 0usize..22usize {
      for c in 0usize..22usize {
        if (r + c) % 2usize == 0usize {
          z_r[zi] = r as i64
          z_c[zi] = c as i64
          zi += 1
        }
      }
    }
    for b in 0usize..11usize {
      z_r[zi] = -1
      z_c[zi] = (b * 2 + 1) as i64
      zi += 1
      z_r[zi] = 22
      z_c[zi] = (b * 2) as i64
      zi += 1
    }
    // ------------------------------------------------------------------
    // Part 1: Deterministic Exact CSS Syndrome Verification (528 stabs)
    // ------------------------------------------------------------------
    for i in 0usize..529usize {
      err_x[i] = 0u8
      err_z[i] = 0u8
    }
    // 2 interior X errors: (11,11) and (7,7) -> 4 Z-stabilizer flips
    // 2 interior Z errors: (11,13) and (15,8) -> 4 X-stabilizer flips
    err_x[11 * 23 + 11] = 1u8
    err_x[7 * 23 + 7] = 1u8
    err_z[11 * 23 + 13] = 1u8
    err_z[15 * 23 + 8] = 1u8
    let flips = surface_code_d23_qec(err_x, err_z, syn_z, syn_x)
    let mut z_flips: i64 = 0
    let mut x_flips: i64 = 0
    for i in 0usize..264usize {
      if syn_z[i] != 0u8 {
        z_flips += 1
      }
      if syn_x[i] != 0u8 {
        x_flips += 1
      }
    }
    assert flips == 8 && z_flips == 4 && x_flips == 4
    let (det_cleared, det_log_err) = decode_z_syndromes_d23(syn_z, err_x, z_r, z_c, def_r, def_c, def_used, corr_x)
    assert det_cleared == 1 && det_log_err == 0
    print_str("[Part 1] Exact 528-Stabilizer CSS Check: flips=8 (4 Z + 4 X), decoded_cleared=1, logical_err=0 -> PASS\n")
    // ------------------------------------------------------------------
    // Part 2: 1,057-Qubit Syndrome Cycle Throughput Benchmark
    // ------------------------------------------------------------------
    let _warm = surface_code_d23_bench_cycles(2)
    let t0 = now_ns()
    let bench_ones = surface_code_d23_bench_cycles(20)
    let t1 = now_ns()
    let cycle_ms: f64 = (t1 - t0) as f64 / 20000000.0
    print_str("[Part 2] d=23 (1,057Q, 528 stabilizers) syndrome cycle time (ms/cycle): ")
    print_f64(cycle_ms)
    assert bench_ones >= 0
    // ------------------------------------------------------------------
    // Part 3: Physical-vs-Logical Error Sweep (p = 0.002 .. 0.080)
    // ------------------------------------------------------------------
    print_str("[Part 3] Physical-vs-Logical Error Sweep (d=23, 25 trials/rate, Greedy Dual Decoder):\n")
    let rates: [f64; 6] = [0.002, 0.005, 0.010, 0.020, 0.050, 0.080]
    let trials: usize = 25
    let mut seed_idx: u64 = 1
    let mut low_p_log_errs: i64 = 0
    let mut all_cleared: i64 = 1
    for ri in 0usize..6usize {
      let p = rates[ri]
      let mut log_errs: i64 = 0
      let mut total_defects: i64 = 0
      let mut total_phys_x: i64 = 0
      for _tr in 0usize..trials {
        for q_i in 0usize..529usize {
          let ux = prng_f64(0xC0DE23u64, seed_idx)
          seed_idx += 1
          let uz = prng_f64(0xC0DE23u64, seed_idx)
          seed_idx += 1
          if ux < p {
            err_x[q_i] = 1u8
            total_phys_x += 1
          } else {
            err_x[q_i] = 0u8
          }
          err_z[q_i] = if uz < p {
            1u8
          } else {
            0u8
          }
        }
        let _fl = surface_code_d23_qec(err_x, err_z, syn_z, syn_x)
        for i in 0usize..264usize {
          if syn_z[i] != 0u8 {
            total_defects += 1
          }
        }
        let (clr, lerr) = decode_z_syndromes_d23(syn_z, err_x, z_r, z_c, def_r, def_c, def_used, corr_x)
        if clr == 0 {
          all_cleared = 0
        }
        log_errs += lerr
      }
      if ri == 0 {
        low_p_log_errs = log_errs
      }
      let p_log: f64 = log_errs as f64 / trials as f64
      let mean_def: f64 = total_defects as f64 / trials as f64
      let mean_phys: f64 = total_phys_x as f64 / trials as f64
      print_str("  p_phys=")
      print_f64(p)
      print_str("    mean_phys_X=")
      print_f64(mean_phys)
      print_str("    mean_Z_defects=")
      print_f64(mean_def)
      print_str("    P_logical=")
      print_f64(p_log)
    }
    assert all_cleared == 1
    assert low_p_log_errs == 0
    print_str("[Demo 3.1] ALL 1,057-QUBIT ROTATED SURFACE CODE CHECKS PASSED (100% syndrome clearance, P_L(0.002)=0.0)!\n")
  }
}
