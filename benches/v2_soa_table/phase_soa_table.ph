// Phase v2 Milestone V2.2 — Native `soa table` With `@cold` Archetype Splitting
// Zero `extern "C"`, zero manual multi-slice plumbing, 128B hot/cold slab separation,
// LLVM `noalias` column pointers, and bounds-check elision on 1,000,000 entities.
soa table Entities {
  px: f32,
  py: f32,
  pz: f32,
  vx: f32,
  vy: f32,
  vz: f32,
  mass: f32,
  energy: f32,
  @cold name_id: u64,
  @cold faction_id: u64,
  @cold mesh_handle: u64,
  @cold anim_state: u64,
  @cold ai_bb0: u64,
  @cold ai_bb1: u64,
  @cold ai_bb2: u64,
  @cold ai_bb3: u64,
  @cold nav0: u64,
  @cold nav1: u64,
  @cold nav2: u64,
  @cold nav3: u64,
}

#fast_math
fn step_entities(ents: &mut Entities, dt: f32, damping: f32, gravity: f32) {
  par for i in 0..ents.len {
    let vx = ents.vx[i] * damping
    let vy = (ents.vy[i] - gravity * dt) * damping
    let vz = ents.vz[i] * damping
    ents.vx[i] = vx
    ents.vy[i] = vy
    ents.vz[i] = vz
    ents.px[i] = ents.px[i] + vx * dt
    ents.py[i] = ents.py[i] + vy * dt
    ents.pz[i] = ents.pz[i] + vz * dt
    ents.energy[i] = 0.5f32 * ents.mass[i] * (vx * vx + vy * vy + vz * vz);
  }
}

fn sum_energy(ents: &Entities) -> f64 {
  par reduce(+, 0.0) for i in 0..ents.len {
    ents.energy[i] as f64
  }
}

fn init_entities(ents: &mut Entities) {
  par for i in 0..ents.len {
    let fi = (i % 1024usize) as f32
    ents.px[i] = fi * 0.01f32
    ents.py[i] = fi * 0.02f32
    ents.pz[i] = fi * 0.03f32
    ents.vx[i] = 1.0f32 + fi * 0.001f32
    ents.vy[i] = 2.0f32 - fi * 0.001f32
    ents.vz[i] = -0.5f32 + fi * 0.0005f32
    ents.mass[i] = 1.0f32 + (i % 7usize) as f32 * 0.25f32
    ents.energy[i] = 0.0f32
    ents.name_id[i] = i as u64 * 3u64 + 1u64
    ents.faction_id[i] = i as u64 & 15u64;
  }
}

fn main() -> i32 {
  let n: usize = 1000000usize
  let steps: usize = 100usize
  let dt: f32 = 0.016f32
  let damping: f32 = 0.999f32
  let gravity: f32 = 9.81f32
  region sim {
    let mut ents = Entities::new(n) in sim
    init_entities(&mut ents)
    // Warmup 5 ticks
    for _w in 0usize..5usize {
      step_entities(&mut ents, dt, damping, gravity);
    }
    // Timed 100 ticks over 1,000,000 entities
    let t0 = now_ns()
    for _s in 0usize..steps {
      step_entities(&mut ents, dt, damping, gravity);
    }
    let t1 = now_ns()
    let total_e = sum_energy(&ents)
    let cold_chk = ents.name_id[0usize] + ents.name_id[n - 1usize] + ents.faction_id[n - 1usize]
    let elapsed_ms = (t1 - t0) as f64 / 1000000.0
    let m_ent_s = (n * steps) as f64 / (t1 - t0) as f64 * 1000.0
    print_str("Phase native soa table (@cold 32B/128B): ")
    print_f64(elapsed_ms)
    print_str(" ms  (")
    print_f64(m_ent_s)
    print_str(" M ent/s)  energy=")
    print_f64(total_e)
    print_str("  cold_chk=")
    print_i64(cold_chk as i64)
    print_str("\n");
  }
  0i32
}
