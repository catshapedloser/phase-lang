// Phase v2.5 — Rosetta Gauntlet R3b (4096x4096 Native `tensor<t2>` 1.60 bpw + ARMv9 SME2 BMOPA/BMOPS)
// Zero `extern "C"`, exact 64-bit FNV-1a checksum parity (`0xd8228648a4911a33`), `live_allocs = 0`.
fn mix32(x0: u32) -> u32 {
  let mut x: u32 = x0 ^ x0 >> 16u32
  x = wrapping_mul(x, 0x7feb352du32)
  x = x ^ x >> 15u32
  x = wrapping_mul(x, 0x846ca68bu32)
  x ^ x >> 16u32
}

fn fnv1a_u64(h: u64, x: u64) -> u64 {
  wrapping_mul(h ^ x, 0x00000100000001b3u64)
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

fn dec2_i8(c: u32) -> i8 {
  if c == 1u32 {
    1i8
  } else if c == 2u32 {
    -1i8
  } else {
    0i8
  }
}

#tile(15)
fn apply_neg128_fix(wt: &[u8], y_f32: &[f32], neg_cols: &[usize], n_neg: usize, y_out: &mut [i32])
  requires wt.len == 4194304usize
  requires y_f32.len == 4096usize
  requires y_out.len == 4096usize
{
  par for row in 0usize..4096usize {
    let mut acc: i32 = y_f32[row] as i32
    let wbase: usize = row * 1024usize
    for j in 0usize..n_neg {
      let col: usize = neg_cols[j]
      let byte_val: u32 = wt[wbase + (col >> 2usize)] as u32
      let code: u32 = byte_val >> ((col & 3usize) << 1usize) as u32 & 3u32
      if code == 1u32 {
        acc = acc - 1i32
      } else if code == 2u32 {
        acc = acc + 1i32
      }
    }
    y_out[row] = acc
  }
}

pub fn main() -> i32 {
  let m: usize = 4096usize
  let k: usize = 4096usize
  let kbytes: usize = 1024usize
  let warmup: usize = 3usize
  let reps: usize = 7usize
  region mem {
    // Pack exact ternary weights into native `tensor<t2>[4096, 4096]` (1.60 bpw + SME2 BMOPA/BMOPS).
    // Staging 16 MiB `trits` slab is freed immediately when nested `region pack_tmp` exits!
    let w_t2 = region pack_tmp {
      let mut trits = alloc<i8>(m * k) in pack_tmp
      for row in 0usize..m {
        let wbase: usize = row * kbytes
        let tbase: usize = row * k
        for b in 0usize..kbytes {
          let bv: u32 = mix32(wrapping_add((wbase + b) as u32, 31337u32)) >> 16u32 & 255u32
          trits[tbase + b * 4usize] = dec2_i8(bv & 3u32)
          trits[tbase + b * 4usize + 1usize] = dec2_i8(bv >> 2u32 & 3u32)
          trits[tbase + b * 4usize + 2usize] = dec2_i8(bv >> 4u32 & 3u32)
          trits[tbase + b * 4usize + 3usize] = dec2_i8(bv >> 6u32 & 3u32)
        }
      }
      bitnet_pack_t2(trits, m, k)
    }
    let mut wt = alloc<u8>(m * kbytes) in mem
    let mut x_i32 = alloc<i32>(k) in mem
    let mut x_127 = alloc<f32>(k) in mem
    let mut neg_cols = alloc<usize>(k) in mem
    let mut y_f32 = alloc<f32>(m) in mem
    let mut y_out = alloc<i32>(m) in mem
    let mut times = alloc<f64>(reps) in mem
    for i in 0usize..m * kbytes {
      wt[i] = (mix32(wrapping_add(i as u32, 31337u32)) >> 16u32 & 255u32) as u8
    }
    for c in 0usize..k {
      x_i32[c] = (mix32(wrapping_add(c as u32, 55555u32)) >> 16u32 & 255u32) as i32 - 128i32
    }
    let mut chk: u64 = 0u64
    for r in 0usize..warmup + reps {
      let t0: u64 = now_ns()
      let mut n_neg: usize = 0usize
      for c in 0usize..k {
        let v: i32 = x_i32[c]
        if v == -128i32 {
          x_127[c] = -127.0f32
          neg_cols[n_neg] = c
          n_neg = n_neg + 1usize
        } else {
          x_127[c] = v as f32
        }
      }
      bitnet_gemv_t2_cpu(&w_t2, x_127, y_f32, 1.0f32)
      apply_neg128_fix(wt, y_f32, neg_cols, n_neg, y_out)
      let t1: u64 = now_ns()
      if r >= warmup {
        times[r - warmup] = (t1 - t0) as f64 / 1000000.0
      }
      if r + 1usize == warmup + reps {
        let mut h: u64 = 0xcbf29ce484222325u64
        for row in 0usize..m {
          h = fnv1a_u64(h, y_out[row] as u32 as u64)
        }
        chk = h
      }
    }
    sort_f64(times, reps)
    print_str("PHASE_RESULT r3_ternary_t2_sme2")
    print_f64(times[reps / 2usize])
    print_f64(times[0usize])
    print_f64(times[reps - 1usize])
    print_i64((chk >> 32u64 & 0xffffffffu64) as i64)
    print_i64((chk & 0xffffffffu64) as i64)
    print_i64(reps as i64)
  }
  if bitnet_live_allocs() != 0i64 || bitnet_live_bytes() != 0i64 {
    return 1i32
  }
  0i32
}
