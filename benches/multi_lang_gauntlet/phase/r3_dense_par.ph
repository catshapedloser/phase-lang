// Phase v2.5 — Rosetta Gauntlet R3a (4096x4096 Dense FP32 GEMV, 15c `#simd` + `par for`)
// Zero `extern "C"`, exact 64-bit FNV-1a checksum parity (`0x3078ee82f570f325`).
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

fn f32_bits_norm(v: f32) -> u32 {
  if v == 0.0f32 {
    0u32
  } else {
    bitcast_f32_u32(v)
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

#simd
#tile(15)
fn gemv_dense_par(w: &[f32], x: &[f32], y: &mut [f32])
  requires w.len == 16777216usize
  requires x.len == 4096usize
  requires y.len == 4096usize
{
  par for row in 0usize..4096usize {
    let base: usize = row * 4096usize
    let mut a0: f32 = 0.0f32
    let mut a1: f32 = 0.0f32
    let mut a2: f32 = 0.0f32
    let mut a3: f32 = 0.0f32
    for q in 0usize..1024usize {
      let c: usize = q * 4usize
      a0 = a0 + w[base + c] * x[c]
      a1 = a1 + w[base + c + 1usize] * x[c + 1usize]
      a2 = a2 + w[base + c + 2usize] * x[c + 2usize]
      a3 = a3 + w[base + c + 3usize] * x[c + 3usize]
    }
    y[row] = a0 + a1 + (a2 + a3)
  }
}

pub fn main() -> i32 {
  let m: usize = 4096usize
  let k: usize = 4096usize
  let warmup: usize = 3usize
  let reps: usize = 7usize
  region mem {
    let mut w = alloc<f32>(m * k) in mem
    let mut x = alloc<f32>(k) in mem
    let mut y = alloc<f32>(m) in mem
    let mut times = alloc<f64>(reps) in mem
    par for i in 0usize..m * k {
      w[i] = ((mix32(wrapping_add(i as u32, 7u32)) >> 20u32 & 7u32) as i32 - 3i32) as f32 * 0.25f32
    }
    for c in 0usize..k {
      x[c] = ((mix32(wrapping_add(c as u32, 99991u32)) >> 20u32 & 7u32) as i32 - 3i32) as f32 * 0.5f32
    }
    let mut chk: u64 = 0u64
    for r in 0usize..warmup + reps {
      let t0: u64 = now_ns()
      gemv_dense_par(w, x, y)
      let t1: u64 = now_ns()
      if r >= warmup {
        times[r - warmup] = (t1 - t0) as f64 / 1000000.0
      }
      if r + 1usize == warmup + reps {
        let mut h: u64 = 0xcbf29ce484222325u64
        for row in 0usize..m {
          h = fnv1a_u64(h, f32_bits_norm(y[row]) as u64)
        }
        chk = h
      }
    }
    sort_f64(times, reps)
    print_str("PHASE_RESULT r3_dense_15c_par")
    print_f64(times[reps / 2usize])
    print_f64(times[0usize])
    print_f64(times[reps - 1usize])
    print_i64((chk >> 32u64 & 0xffffffffu64) as i64)
    print_i64((chk & 0xffffffffu64) as i64)
    print_i64(reps as i64)
  }
  0i32
}
