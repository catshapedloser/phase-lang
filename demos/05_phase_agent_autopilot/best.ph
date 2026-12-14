// Phase v2 Flagship Demo 5 — Autonomous Self-Evolving Agent Autopilot Draft (Buggy!)
//
// Deliberate draft defect (`E_NO_ACTIVE_REGION`): `main()` allocates `ParticleSwarm::new(n) in sim`
// and `alloc<f32>(16) in sim` without opening `region sim { ... }`.
// The autonomous Phase Agent Autopilot diagnoses this via `phasec query` + `phasec check --format json`,
// synthesizes a CRC-32C binary `PHPT` patch, verifies 0 unproven contracts (< 300 us cold witness_v6),
// and superoptimizes `step_swarm_physics_ml` via matched `-O3` vs `-O3` Contextual LinTS `phasec autotune`!
soa table ParticleSwarm {
  px: f32,
  py: f32,
  pz: f32,
  vx: f32,
  vy: f32,
  vz: f32,
  mass: f32,
  score: f32,
  @cold entity_id: u64,
  @cold faction: u64,
}

#simd
#schedule("cpu_gcd")
#unroll(4)
#fuse(3)
#assume_contracts
#fast_math
pub fn step_swarm_physics_ml(s: &mut ParticleSwarm, w: &[f32], dt: f32, damping: f32, n: usize)
  requires s.len == n && w.len == 16
{
  let sub_dt: f32 = dt * 0.125f32
  let w0: f32 = w[0]
  let w1: f32 = w[1]
  let w2: f32 = w[2]
  let w3: f32 = w[3]
  let w4: f32 = w[4]
  let w5: f32 = w[5]
  let w6: f32 = w[6]
  let w7: f32 = w[7]
  let w8: f32 = w[8]
  let w9: f32 = w[9]
  let w10: f32 = w[10]
  let w11: f32 = w[11]
  let w12: f32 = w[12]
  let w13: f32 = w[13]
  let w14: f32 = w[14]
  let w15: f32 = w[15]
  par for i in 0..n {
    let mut x: f32 = s.px[i]
    let mut y: f32 = s.py[i]
    let mut z: f32 = s.pz[i]
    let mut cvx: f32 = s.vx[i]
    let mut cvy: f32 = s.vy[i]
    let mut cvz: f32 = s.vz[i]
    let m_i: f32 = s.mass[i]
    let inv_m: f32 = if m_i > 0.0f32 {
      1.0f32 / m_i
    } else {
      1.0f32
    }
    for sub in 0..8 {
      let r2: f32 = x * x + y * y + z * z + 0.35f32
      let inv_r: f32 = 1.0f32 / (r2 * 0.5f32 + 1.0f32)
      let inv_r2: f32 = inv_r * inv_r
      let fx: f32 = -0.22f32 * x * inv_r2 - 0.035f32 * cvx
      let fy: f32 = -0.22f32 * y * inv_r2 - 9.81f32 * m_i * 0.008f32 - 0.035f32 * cvy
      let fz: f32 = -0.22f32 * z * inv_r2 - 0.035f32 * cvz
      cvx = (cvx + fx * inv_m * sub_dt) * damping
      cvy = (cvy + fy * inv_m * sub_dt) * damping
      cvz = (cvz + fz * inv_m * sub_dt) * damping
      x += cvx * sub_dt
      y += cvy * sub_dt
      z += cvz * sub_dt
      let _sub = sub
    }
    s.vx[i] = cvx
    s.vy[i] = cvy
    s.vz[i] = cvz
    s.px[i] = x
    s.py[i] = y
    s.pz[i] = z
    // 2-Layer fused MLP tactical threat/energy scorer
    let h0: f32 = w0 * x + w1 * y + w2 * cvx + w3 * cvy + w12
    let h1: f32 = w4 * y + w5 * z + w6 * cvy + w7 * cvz + w13
    let h2: f32 = w8 * x + w9 * z + w10 * cvx + w11 * cvz + w14
    let a0: f32 = if h0 > 0.0f32 {
      h0
    } else {
      0.0f32
    }
    let a1: f32 = if h1 > 0.0f32 {
      h1
    } else {
      0.0f32
    }
    let a2: f32 = if h2 > 0.0f32 {
      h2
    } else {
      0.0f32
    }
    let l2: f32 = a0 * 0.45f32 + a1 * 0.35f32 + a2 * 0.20f32 + w15
    s.score[i] = l2 / (1.0f32 + l2 * l2 * 0.05f32)
  }
}

pub fn sum_swarm_scores(s: &ParticleSwarm, n: usize) -> f64
  requires s.len == n
{
  par reduce(+, 0.0) for i in 0..n {
    s.score[i] as f64
  }
}

pub fn main() {
  region sim {
    let n: usize = 131072
    let mut swarm = ParticleSwarm::new(n) in sim
    let w = alloc<f32>(16) in sim
    for i in 0..n {
      let fi: f32 = (i % 256usize) as f32
      swarm.px[i] = (fi - 128.0f32) * 0.03125f32
      swarm.py[i] = (fi * 0.5f32 + 8.0f32) * 0.0625f32
      swarm.pz[i] = (256usize - i % 256usize) as f32 * 0.03125f32
      swarm.vx[i] = 0.25f32
      swarm.vy[i] = -0.125f32
      swarm.vz[i] = 0.1875f32
      swarm.mass[i] = 1.0f32 + fi * 0.00390625f32
      swarm.score[i] = 0.0f32
      swarm.entity_id[i] = i as u64
      swarm.faction[i] = (i & 3usize) as u64
    }
    w[0] = 0.25f32
    w[1] = -0.125f32
    w[2] = 0.5f32
    w[3] = 0.125f32
    w[4] = -0.25f32
    w[5] = 0.375f32
    w[6] = -0.125f32
    w[7] = 0.625f32
    w[8] = 0.125f32
    w[9] = -0.375f32
    w[10] = 0.25f32
    w[11] = -0.125f32
    w[12] = 0.05f32
    w[13] = 0.1f32
    w[14] = -0.05f32
    w[15] = 0.025f32
    let mut checksum: f64 = 0.0
    for f in 0..192 {
      let dt: f32 = 0.016f32 + (f % 4) as f32 * 0.0005f32
      step_swarm_physics_ml(&mut swarm, w, dt, 0.995f32, n)
      checksum += sum_swarm_scores(&swarm, n)
    }
    print_f64(checksum)
  }
}
