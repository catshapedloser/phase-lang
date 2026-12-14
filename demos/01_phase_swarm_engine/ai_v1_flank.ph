// Phase v2 Flagship Demo 1 — Native Hot-Reload Plugin V1: Tactical Flanking Pincer AI
//
// ZERO `extern "C"`! Compiled directly with `phasec build --dylib`.
// Automatically exports `_phase_plugin_describe` with SHA-256 + CRC-32C SoA ABI fingerprint.
// Pure CPU/NEON logic (no Metal framework linked into plugin .dylib).
const PHASE_PLUGIN_VERSION: u32 = 1u32;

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
  let phase_t: f32 = (frame % 360u64) as f32 * 0.017453292f32
  let pulse: f32 = 0.045f32 * sin(phase_t as f64) as f32
  let damp: f32 = 0.90f32
  // Hot-column-only loop (never touches @cold mesh_id or @cold faction!)
  for i in 0usize..w.len {
    let eid: u32 = w.eid[i]
    let fac: u32 = eid & 3u32
    let squad_lane: f32 = (eid >> 2u32 & 31u32) as f32 / 31.0f32
    let stance_boost: f32 = 0.65f32 + 0.70f32 * clamp_f32(w.score[i], 0.0f32, 1.5f32)
    // 4-corner coordinated flanking pincer arcs curving around the central arena monolith (0.5, 0.5)
    let mut tx: f32 = 0.22f32
    let mut ty: f32 = 0.22f32
    let mut fx_bias: f32 = 0.0f32
    let mut fy_bias: f32 = 0.0f32
    if fac == 0u32 {
      // Cyan faction: North-West pincer spearhead sweeping East along upper arc
      tx = 0.16f32 + 0.56f32 * squad_lane
      ty = 0.14f32 + 0.16f32 * (1.0f32 - squad_lane) + pulse
      fx_bias = 0.55f32
      fy_bias = -0.18f32
    } else if fac == 1u32 {
      // Amber faction: South-East pincer spearhead sweeping West along lower arc
      tx = 0.84f32 - 0.56f32 * squad_lane
      ty = 0.86f32 - 0.16f32 * (1.0f32 - squad_lane) - pulse
      fx_bias = -0.55f32
      fy_bias = 0.18f32
    } else if fac == 2u32 {
      // Emerald faction: North-East vertical flank diving South along right corridor
      tx = 0.85f32 - 0.15f32 * squad_lane + pulse
      ty = 0.18f32 + 0.58f32 * squad_lane
      fx_bias = 0.16f32
      fy_bias = 0.55f32
    } else {
      // Magenta faction: South-West vertical flank rising North along left corridor
      tx = 0.15f32 + 0.15f32 * squad_lane - pulse
      ty = 0.82f32 - 0.58f32 * squad_lane
      fx_bias = -0.16f32
      fy_bias = -0.55f32
    }
    let x: f32 = w.px[i]
    let y: f32 = w.py[i]
    // Attraction toward tactical flank lane
    let dx: f32 = tx - x
    let dy: f32 = ty - y
    // Central monolith repulsion (keeps center clearly hollowed out during V1 flanking!)
    let cx: f32 = x - 0.50f32
    let cy: f32 = y - 0.50f32
    let r2: f32 = cx * cx + cy * cy + 0.004f32
    let rep: f32 = if r2 < 0.09f32 {
      0.16f32 / r2
    } else {
      0.0f32
    }
    let ax: f32 = (dx * 5.8f32 + fx_bias * 0.45f32 + cx * rep) * stance_boost
    let ay: f32 = (dy * 5.8f32 + fy_bias * 0.45f32 + cy * rep) * stance_boost
    let mut nvx: f32 = w.vx[i] * damp + ax * dt
    let mut nvy: f32 = w.vy[i] * damp + ay * dt
    nvx = clamp_f32(nvx, -1.6f32, 1.6f32)
    nvy = clamp_f32(nvy, -1.6f32, 1.6f32)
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
