// Bench 4.3B: d=23 (1,057Q, 528 stabilizers) Rotated Surface Code QEC Clifford Tableau
extern "C" {
  fn phase_clifford_new(num_qubits: u32) -> *mut u8;
  fn phase_clifford_free(tab: *mut u8);
  fn phase_clifford_memory_bytes(tab: *u8) -> usize;
  fn phase_clifford_h(tab: *mut u8, q: u32);
  fn phase_clifford_x(tab: *mut u8, q: u32);
  fn phase_clifford_z(tab: *mut u8, q: u32);
  fn phase_clifford_cnot(tab: *mut u8, ctrl: u32, targ: u32);
  fn phase_clifford_sample_syndrome(
    tab: *mut u8,
    ancillas: *u32,
    num_ancillas: usize,
    rng_state: *mut u64,
    out_bits: *mut u8,
    reset_ancillas: bool,
  ) -> usize;
}

fn run_qec_round(
  tab: *mut u8,
  is_z: &[i32],
  ancs: &[u32],
  qs: &[u32],
  n_qs: &[u32],
  n_stabs: usize,
  rng: &mut u64,
  out_syn: &mut [u8],
) {
  for i in 0usize..n_stabs {
    let anc = ancs[i]
    let nq = n_qs[i] as usize
    let base = i * 4usize
    if is_z[i] != 0i32 {
      for k in 0usize..nq {
        phase_clifford_cnot(tab, qs[base + k], anc)
      }
    } else {
      phase_clifford_h(tab, anc)
      for k in 0usize..nq {
        phase_clifford_cnot(tab, anc, qs[base + k])
      }
      phase_clifford_h(tab, anc)
    }
  }
  let _ = phase_clifford_sample_syndrome(
    tab, &ancs[0] as *u32, n_stabs, rng as *mut u64, &mut out_syn[0] as *mut u8, true
  )
}

pub fn main() {
  region r {
    let d: u32 = 23u32
    let max_stabs: usize = 528usize // d*d - 1 = 528
    let n_tot: u32 = 1057u32       // d*d + 528 = 1057

    let is_z = alloc<i32>(max_stabs) in r
    let ancs = alloc<u32>(max_stabs) in r
    let qs = alloc<u32>(max_stabs * 4usize) in r
    let n_qs = alloc<u32>(max_stabs) in r

    let mut count: usize = 0
    let mut next_anc: u32 = d * d
    for row in 0u32..(d - 1u32) {
      for col in 0u32..(d - 1u32) {
        is_z[count] = if ((row + col) % 2u32) == 0u32 { 1i32 } else { 0i32 }
        ancs[count] = next_anc
        let b = count * 4usize
        qs[b + 0usize] = row * d + col
        qs[b + 1usize] = row * d + col + 1u32
        qs[b + 2usize] = (row + 1u32) * d + col
        qs[b + 3usize] = (row + 1u32) * d + col + 1u32
        n_qs[count] = 4u32
        count += 1usize
        next_anc += 1u32
      }
    }
    let br: u32 = (d - 1u32) * d
    let mut col: u32 = 0u32
    while col + 1u32 < d {
      is_z[count] = 1i32
      ancs[count] = next_anc
      qs[count * 4usize + 0usize] = col + 1u32
      qs[count * 4usize + 1usize] = col + 2u32
      n_qs[count] = 2u32
      count += 1usize
      next_anc += 1u32

      is_z[count] = 1i32
      ancs[count] = next_anc
      qs[count * 4usize + 0usize] = br + col
      qs[count * 4usize + 1usize] = br + col + 1u32
      n_qs[count] = 2u32
      count += 1usize
      next_anc += 1u32
      col += 2u32
    }
    let mut row: u32 = 0u32
    while row + 1u32 < d {
      is_z[count] = 0i32
      ancs[count] = next_anc
      qs[count * 4usize + 0usize] = row * d
      qs[count * 4usize + 1usize] = (row + 1u32) * d
      n_qs[count] = 2u32
      count += 1usize
      next_anc += 1u32

      is_z[count] = 0i32
      ancs[count] = next_anc
      qs[count * 4usize + 0usize] = (row + 1u32) * d + (d - 1u32)
      qs[count * 4usize + 1usize] = (row + 2u32) * d + (d - 1u32)
      n_qs[count] = 2u32
      count += 1usize
      next_anc += 1u32
      row += 2u32
    }
    assert count == max_stabs
    assert next_anc == n_tot

    let tab = phase_clifford_new(n_tot)
    let base_syn = alloc<u8>(max_stabs) in r
    let cur_syn = alloc<u8>(max_stabs) in r
    let mut rng: u64 = 314159u64

    // Warmup + initial stabilizer projection
    run_qec_round(tab, is_z, ancs, qs, n_qs, count, &mut rng, base_syn)

    // Inject 2 X + 2 Z errors and verify exact syndrome detection
    let x_errs: [u32; 2] = [11u32 * d + 11u32, 7u32 * d + 7u32]
    let z_errs: [u32; 2] = [11u32 * d + 13u32, 15u32 * d + 8u32]
    phase_clifford_x(tab, x_errs[0])
    phase_clifford_x(tab, x_errs[1])
    phase_clifford_z(tab, z_errs[0])
    phase_clifford_z(tab, z_errs[1])
    run_qec_round(tab, is_z, ancs, qs, n_qs, count, &mut rng, cur_syn)

    let mut detected_flips: usize = 0
    for i in 0usize..count {
      let mut parity: usize = 0
      let nq = n_qs[i] as usize
      let base = i * 4usize
      for e in 0usize..2usize {
        let eq = if is_z[i] != 0i32 { x_errs[e] } else { z_errs[e] }
        for k in 0usize..nq {
          if qs[base + k] == eq { parity = parity ^ 1usize }
        }
      }
      let actual = if (base_syn[i] ^ cur_syn[i]) != 0u8 { 1usize } else { 0usize }
      assert actual == parity
      if actual != 0usize { detected_flips += 1usize }
    }
    assert detected_flips > 0usize

    // Steady-state 25 QEC syndrome rounds (>= 50 ms)
    let rounds: usize = 25
    let t0 = now_ns()
    for _it in 0usize..rounds {
      run_qec_round(tab, is_z, ancs, qs, n_qs, count, &mut rng, cur_syn)
    }
    let t1 = now_ns()
    let ms = ((t1 - t0) as f64) / 1.0e6 / (rounds as f64)
    let mem_kib = (phase_clifford_memory_bytes(tab as *u8) as f64) / 1024.0

    print_f64(ms)
    print_f64(mem_kib)
    print_i64(detected_flips as i64)

    phase_clifford_free(tab)
  }
}
