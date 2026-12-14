// Phase v2.5 — Rosetta Gauntlet R1 (100K-Entity Spatial Swarm Tick, 15c `soa table` + `par for`)
// Native `soa table Swarm` (`@cold` metadata columns) + `par for` multi-core physics, 0 `extern "C"`.
soa table Swarm {
  px: f64,
  py: f64,
  pz: f64,
  vx: f64,
  vy: f64,
  vz: f64,
  cell: u32,
  @cold mass: f64,
  @cold hp: f64,
  @cold flags: u32,
}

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

fn f64_bits_norm(v: f64) -> u64 {
  if v == 0.0 {
    0u64
  } else {
    bitcast_f64_u64(v)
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

fn init_swarm(ents: &mut Swarm) {
  par for i in 0usize..ents.len {
    let iu: u32 = i as u32
    let h0: u32 = mix32(wrapping_add(iu, 1u32))
    let h1: u32 = mix32(wrapping_add(iu, 100001u32))
    let h2: u32 = mix32(wrapping_add(iu, 200001u32))
    let h3: u32 = mix32(wrapping_add(iu, 300001u32))
    ents.px[i] = (h0 & 1023u32) as f64 + (h0 >> 10u32 & 15u32) as f64 * 0.0625
    ents.py[i] = (h0 >> 14u32 & 1023u32) as f64 + (h0 >> 24u32 & 15u32) as f64 * 0.0625
    ents.pz[i] = (h1 & 255u32) as f64 + (h1 >> 8u32 & 15u32) as f64 * 0.0625
    ents.vx[i] = ((h2 & 63u32) as f64 - 32.0) * 0.25
    ents.vy[i] = ((h2 >> 6u32 & 63u32) as f64 - 32.0) * 0.25
    ents.vz[i] = ((h2 >> 12u32 & 31u32) as f64 - 16.0) * 0.25
    ents.cell[i] = 0u32
    ents.mass[i] = 1.0 + (h3 & 7u32) as f64 * 0.25
    ents.hp[i] = 100.0
    ents.flags[i] = h3 & 255u32
  }
}

fn copy_state(dst: &mut Swarm, src: &Swarm) {
  par for i in 0usize..dst.len {
    dst.px[i] = src.px[i]
    dst.py[i] = src.py[i]
    dst.pz[i] = src.pz[i]
    dst.vx[i] = src.vx[i]
    dst.vy[i] = src.vy[i]
    dst.vz[i] = src.vz[i]
  }
}

#tile(15)
fn integrate_par(ents: &mut Swarm, grid: &[u32])
  requires grid.len == 4096usize
{
  let dt: f64 = 0.015625
  let drag: f64 = 0.9921875
  let vortex: f64 = 0.03125
  let repulse: f64 = 0.0001220703125
  let grav: f64 = -0.125
  let restore_z: f64 = 0.015625
  par for i in 0usize..ents.len {
    let density: f64 = grid[ents.cell[i] as usize] as f64
    let px: f64 = ents.px[i]
    let py: f64 = ents.py[i]
    let pz: f64 = ents.pz[i]
    let dx: f64 = px - 512.0
    let dy: f64 = py - 512.0
    let ax: f64 = -dy * vortex + dx * density * repulse
    let ay: f64 = dx * vortex + dy * density * repulse
    let az: f64 = grav - pz * restore_z
    let mut nvx: f64 = (ents.vx[i] + ax * dt) * drag
    let mut nvy: f64 = (ents.vy[i] + ay * dt) * drag
    let mut nvz: f64 = (ents.vz[i] + az * dt) * drag
    let mut npx: f64 = px + nvx * dt
    let mut npy: f64 = py + nvy * dt
    let mut npz: f64 = pz + nvz * dt
    if npx < 0.0 {
      npx = -npx
      nvx = -nvx * 0.5
    } else if npx >= 1024.0 {
      npx = 2048.0 - npx
      nvx = -nvx * 0.5
    }
    if npy < 0.0 {
      npy = -npy
      nvy = -nvy * 0.5
    } else if npy >= 1024.0 {
      npy = 2048.0 - npy
      nvy = -nvy * 0.5
    }
    if npz < 0.0 {
      npz = -npz
      nvz = -nvz * 0.5
    } else if npz >= 256.0 {
      npz = 512.0 - npz
      nvz = -nvz * 0.5
    }
    ents.px[i] = npx
    ents.py[i] = npy
    ents.pz[i] = npz
    ents.vx[i] = nvx
    ents.vy[i] = nvy
    ents.vz[i] = nvz
  }
}

fn step_ticks_par(ents: &mut Swarm, grid: &mut [u32])
  requires grid.len == 4096usize
{
  let n: usize = ents.len
  for _tick in 0usize..10usize {
    for c in 0usize..4096usize {
      grid[c] = 0u32
    }
    for i in 0usize..n {
      let cx: u32 = (ents.px[i] * 0.0625) as i32 as u32 & 63u32
      let cy: u32 = (ents.py[i] * 0.0625) as i32 as u32 & 63u32
      let c: u32 = cy << 6u32 | cx
      ents.cell[i] = c
      let ci: usize = c as usize
      grid[ci] = grid[ci] + 1u32
    }
    integrate_par(ents, grid)
  }
}

fn hash_r1(ents: &Swarm, grid: &[u32]) -> u64 {
  let mut h: u64 = 0xcbf29ce484222325u64
  for i in 0usize..ents.len {
    h = fnv1a_u64(h, f64_bits_norm(ents.px[i]))
    h = fnv1a_u64(h, f64_bits_norm(ents.py[i]))
    h = fnv1a_u64(h, f64_bits_norm(ents.pz[i]))
    h = fnv1a_u64(h, f64_bits_norm(ents.vx[i]))
    h = fnv1a_u64(h, f64_bits_norm(ents.vy[i]))
    h = fnv1a_u64(h, f64_bits_norm(ents.vz[i]))
  }
  for c in 0usize..4096usize {
    h = fnv1a_u64(h, grid[c] as u64)
  }
  h
}

pub fn main() -> i32 {
  let n: usize = 100000usize
  let warmup: usize = 3usize
  let reps: usize = 7usize
  region mem {
    let mut init_e = Swarm::new(n) in mem
    let mut ents = Swarm::new(n) in mem
    let mut grid = alloc<u32>(4096usize) in mem
    let mut times = alloc<f64>(reps) in mem
    init_swarm(&mut init_e)
    let mut chk: u64 = 0u64
    for r in 0usize..warmup + reps {
      copy_state(&mut ents, &init_e)
      let t0: u64 = now_ns()
      step_ticks_par(&mut ents, grid)
      let t1: u64 = now_ns()
      if r >= warmup {
        times[r - warmup] = (t1 - t0) as f64 / 1000000.0
      }
      if r + 1usize == warmup + reps {
        chk = hash_r1(&ents, grid)
      }
    }
    sort_f64(times, reps)
    print_str("PHASE_RESULT r1_soa_15c_par")
    print_f64(times[reps / 2usize])
    print_f64(times[0usize])
    print_f64(times[reps - 1usize])
    print_i64((chk >> 32u64 & 0xffffffffu64) as i64)
    print_i64((chk & 0xffffffffu64) as i64)
    print_i64(reps as i64)
  }
  0i32
}
