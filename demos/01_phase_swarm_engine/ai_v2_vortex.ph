// Phase v2 Flagship Demo 1 — Native Hot-Reload Plugin V2: Twin-Spiral Harmonic Vortex AI
//
// ZERO `extern "C"`! Compiled directly with `phasec build --dylib`.
// Identical `soa table Entity` ABI layout as V1 & Host -> live < 1 ms hot-swap preserving
// 100% of entity coordinates, velocities, IDs, scores, and @cold mesh_id / faction state!
const PHASE_PLUGIN_VERSION: u32 = 2u32;

soa table Entity {
  px: f32,
  py: f32,
  vx: f32,
  vy: f32,
  eid: u32,
  score: f32,
  @cold mesh_id: u64,
  @cold faction: u64,
}

fn clamp_f32(v: f32, lo: f32, hi: f32) -> f32 {
  if v < lo {
    lo
  } else if v > hi {
    hi
  } else {
    v
  }
}

fn phase_plugin_step(w: &mut Entity, dt: f32, frame: u64) {
  let spin_phase: f32 = (frame % 720u64) as f32 * 0.017453292f32
  let wave_amp: f32 = 0.035f32 * cos(spin_phase as f64) as f32
  let damp: f32 = 0.91f32
  // Hot-column-only loop transforming the live swarm into concentric double-arm spiral vortex rings
  for i in 0usize..w.len {
    let eid: u32 = w.eid[i]
    let fac: u32 = eid & 3u32
    let arm_off: f32 = (eid >> 2u32 & 15u32) as f32 * 0.0045f32
    let stance_boost: f32 = 0.75f32 + 0.65f32 * clamp_f32(w.score[i], 0.0f32, 1.5f32)
    // Faction-specific harmonic orbital rings around center (0.5, 0.5)
    let base_r: f32 = if fac == 0u32 {
      0.11f32
    } else if fac == 1u32 {
      0.20f32
    } else if fac == 2u32 {
      0.29f32
    } else {
      0.38f32
    }
    let target_r: f32 = base_r + arm_off + wave_amp
    let x: f32 = w.px[i]
    let y: f32 = w.py[i]
    let dx: f32 = x - 0.50f32
    let dy: f32 = y - 0.50f32
    let dist: f32 = sqrt((dx * dx + dy * dy + 0.00025f32) as f64) as f32
    let inv_d: f32 = 1.0f32 / dist
    // Unit radial (rx, ry) and counter-clockwise tangential swirl (-ry, rx)
    let rx: f32 = dx * inv_d
    let ry: f32 = dy * inv_d
    let tx: f32 = -ry
    let ty: f32 = rx
    // Harmonic 2-arm spiral radial pinch modulated by (rx^2 - ry^2) = cos(2*theta)
    let cos2: f32 = rx * rx - ry * ry
    let sin2: f32 = 2.0f32 * rx * ry
    let desired_r: f32 = target_r + 0.038f32 * (cos2 * 0.7f32 + sin2 * 0.7f32)
    let radial_err: f32 = desired_r - dist
    // Strong spring to spiral shell + high-speed orbital tangential swirl
    let swirl_speed: f32 = (2.15f32 - base_r * 1.4f32) * stance_boost
    let ax: f32 = rx * radial_err * 14.0f32 + tx * swirl_speed
    let ay: f32 = ry * radial_err * 14.0f32 + ty * swirl_speed
    let mut nvx: f32 = w.vx[i] * damp + ax * dt
    let mut nvy: f32 = w.vy[i] * damp + ay * dt
    nvx = clamp_f32(nvx, -2.2f32, 2.2f32)
    nvy = clamp_f32(nvy, -2.2f32, 2.2f32)
    let mut npx: f32 = x + nvx * dt
    let mut npy: f32 = y + nvy * dt
    if npx < 0.03f32 {
      npx = 0.03f32
      nvx = -nvx * 0.5f32
    } else if npx > 0.97f32 {
      npx = 0.97f32
      nvx = -nvx * 0.5f32
    }
    if npy < 0.03f32 {
      npy = 0.03f32
      nvy = -nvy * 0.5f32
    } else if npy > 0.97f32 {
      npy = 0.97f32
      nvy = -nvy * 0.5f32
    }
    w.px[i] = npx
    w.py[i] = npy
    w.vx[i] = nvx
    w.vy[i] = nvy
  }
}
