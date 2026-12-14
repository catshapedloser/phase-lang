// Phase v2 Flagship Demo 1 — Adversarial Bad-ABI Plugin (MUST be rejected before stepping!)
//
// Deliberately breaks the `soa table Entity` layout by inserting `mana: f32` and marking
// `vx` as `@cold`. `hot_reload_swap` validates Layer-1 (SHA-256 + CRC-32C field-table
// recomputation) and Layer-2 (host layout match) and rejects this dylib deterministically
// WITHOUT ever invoking `phase_plugin_step`.
const PHASE_PLUGIN_VERSION: u32 = 99u32;

soa table Entity {
  mana: f32,
  px: f32,
  py: f32,
  @cold vx: f32,
  vy: f32,
  eid: u32,
  score: f32,
  @cold mesh_id: u64,
  @cold faction: u64,
}

fn phase_plugin_step(w: &mut Entity, dt: f32, frame: u64) {
  let _w: usize = w.len
  let _dt: f32 = dt
  let _f: u64 = frame
  // If ABI validation ever failed to reject this plugin, this trap fires immediately!
  assert false
}
