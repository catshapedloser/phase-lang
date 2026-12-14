// Phase v2 Flagship Demo 1 — Real-Time Native Phase Swarm + QTT Volumetric GI +
// Symplectic Tactical AI + Live < 1 ms ABI-Hashed Hot-Reload Game Engine
//
// 100% PURE NATIVE PHASE — ZERO `extern "C"` BOILERPLATE!
// Combines ALL Milestone V2.2 + V2.3 subsystems in one live engine loop:
//   1. `soa table Entity` (N = 65,536 agents, 128B cacheline-aligned hot/cold split)
//   2. `region frame` deterministic O(1) bump-reset per-frame scratch arena
//   3. Native `qtt_compress_l1sh` (64^3 x 4 L1-SH TT-SVD) + Metal 3D hardware trilinear GI
//   4. Native `sb_replan_tactical` (128-squad, 512-spin quantum-inspired formation optimizer < 1.3 ms)
//   5. Native `hot_reload_open` / `swap` / `step` with SHA-256 + CRC-32C SoA ABI verification:
//      V1 (`ai_v1_flank.dylib`) -> reject adversarial `ai_bad_abi.dylib` -> live < 1 ms swap
//      to V2 (`ai_v2_vortex.dylib`) with 100% live state preservation!
//   6. Native `write_ppm` visual frame renderer (`before_hotswap.ppm`, `after_hotswap.ppm`,
//      `qtt_gi_heatmap.ppm`)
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

fn clamp01(v: f32) -> f32 {
  if !(v >= 0.0f32) {
    0.0f32
  } else if v > 1.0f32 {
    1.0f32
  } else {
    v
  }
}

fn to_u8(v: f32) -> u8 {
  let c: f32 = clamp01(v)
  let scaled: i32 = (c * 255.0f32 + 0.5f32) as i32
  if scaled < 0i32 {
    0u8
  } else if scaled > 255i32 {
    255u8
  } else {
    scaled as u8
  }
}

fn save_ppm(p0: str, p1: str, p2: str, w: usize, h: usize, rgb: &[u8]) -> i32 {
  let r0: i32 = write_ppm(p0, w, h, rgb)
  if r0 == 0i32 {
    return 0i32
  }
  let r1: i32 = write_ppm(p1, w, h, rgb)
  if r1 == 0i32 {
    return 0i32
  }
  write_ppm(p2, w, h, rgb)
}

fn render_qtt_heatmap(qtt_h: i64, img_w: usize, img_h: usize, out_rgb: &mut [u8], bg_luma: &mut [f32]) -> i32 {
  let total_px: usize = img_w * img_h
  region qbuf {
    let mut dummy_b = alloc<i32>(3usize) in qbuf
    let mut coords = alloc<f32>(total_px * 4usize) in qbuf
    let mut samples = alloc<f32>(total_px * 4usize) in qbuf
    for y in 0usize..img_h {
      let fy: f32 = (y as f32 + 0.5f32) / img_h as f32
      for x in 0usize..img_w {
        let fx: f32 = (x as f32 + 0.5f32) / img_w as f32
        let q: usize = (y * img_w + x) * 4usize
        coords[q + 0usize] = fx
        coords[q + 1usize] = fy
        coords[q + 2usize] = 0.42f32
        coords[q + 3usize] = 0.0f32
      }
    }
    // Full initial upload (n_bricks = 0) + Metal 3D hardware trilinear sampling (filter_mode = 1)
    let rc: i32 = qtt_metal_upload_sample(qtt_h, &dummy_b, 0usize, &coords, &mut samples, total_px, 1.0f32, 1i32)
    if rc != 0i32 {
      return rc
    }
    // Normalize L0 irradiance dynamically for crisp perceptual contrast
    let mut lo_v: f32 = 1e9f32
    let mut hi_v: f32 = -1e9f32
    for p in 0usize..total_px {
      let l0: f32 = samples[p * 4usize]
      if l0 < lo_v {
        lo_v = l0
      }
      if l0 > hi_v {
        hi_v = l0
      }
    }
    let span: f32 = if hi_v - lo_v > 1e-5f32 {
      hi_v - lo_v
    } else {
      1.0f32
    }
    for p in 0usize..total_px {
      let q: usize = p * 4usize
      let l0: f32 = (samples[q + 0usize] - lo_v) / span
      let lx: f32 = samples[q + 1usize]
      let ly: f32 = samples[q + 2usize]
      let lz: f32 = samples[q + 3usize]
      bg_luma[p] = clamp01(l0)
      // Rich inferno-style irradiance palette + subtle directional L1-SH chromatic tint
      let t: f32 = clamp01(l0)
      let dir_r: f32 = clamp01(0.5f32 + lx * 0.85f32) - 0.5f32
      let dir_g: f32 = clamp01(0.5f32 + ly * 0.85f32) - 0.5f32
      let dir_b: f32 = clamp01(0.5f32 + lz * 0.85f32) - 0.5f32
      let r: f32 = clamp01(0.06f32 + 1.15f32 * t * t + 0.35f32 * t + 0.16f32 * dir_r)
      let g: f32 = clamp01(0.03f32 + 0.95f32 * t * t * t + 0.18f32 * t + 0.14f32 * dir_g)
      let b: f32 = clamp01(0.14f32 + 0.72f32 * t * (1.0f32 - t) * 2.4f32 + 0.40f32 * t * t * t + 0.16f32 * dir_b)
      let o: usize = p * 3usize
      out_rgb[o + 0usize] = to_u8(r)
      out_rgb[o + 1usize] = to_u8(g)
      out_rgb[o + 2usize] = to_u8(b)
    }
  }
  0i32
}

fn render_swarm_frame(ents: &Entity, bg_luma: &[f32], img_w: usize, img_h: usize, is_vortex: bool, out_rgb: &mut [u8]) {
  let total_px: usize = img_w * img_h
  region rbuf {
    let mut acc_r = alloc<f32>(total_px) in rbuf
    let mut acc_g = alloc<f32>(total_px) in rbuf
    let mut acc_b = alloc<f32>(total_px) in rbuf
    // Subtle deep-indigo QTT volumetric GI floor backdrop + crisp grid lines + center beacon
    for y in 0usize..img_h {
      let dy: f32 = y as f32 / img_h as f32 - 0.5f32
      let grid_y: bool = y % 64usize == 0usize
      for x in 0usize..img_w {
        let dx: f32 = x as f32 / img_w as f32 - 0.5f32
        let p: usize = y * img_w + x
        let gi: f32 = bg_luma[p]
        let mut r: f32 = 0.025f32 + 0.08f32 * gi
        let mut g: f32 = 0.035f32 + 0.11f32 * gi
        let mut b: f32 = 0.075f32 + 0.19f32 * gi
        if grid_y || x % 64usize == 0usize {
          r = r + 0.035f32
          g = g + 0.045f32
          b = b + 0.065f32
        }
        // Central arena landmark (monolith ring in V1, bright vortex core in V2)
        let r2: f32 = dx * dx + dy * dy
        if is_vortex {
          if r2 < 0.0045f32 {
            let core: f32 = 1.0f32 - r2 / 0.0045f32
            r = r + 0.85f32 * core
            g = g + 0.65f32 * core
            b = b + 1.00f32 * core
          }
        } else {
          if r2 < 0.0055f32 && r2 > 0.0028f32 {
            r = r + 0.55f32
            g = g + 0.22f32
            b = b + 0.18f32
          }
        }
        acc_r[p] = r
        acc_g[p] = g
        acc_b[p] = b
      }
    }
    // Additive splatting of all 65,536 live swarm entities + velocity motion streak
    let fw: f32 = (img_w - 1usize) as f32
    let fh: f32 = (img_h - 1usize) as f32
    for i in 0usize..ents.len {
      let px: f32 = clamp01(ents.px[i])
      let py: f32 = clamp01(ents.py[i])
      let vx: f32 = ents.vx[i]
      let vy: f32 = ents.vy[i]
      let fac: u64 = ents.faction[i] & 3u64
      let energy: f32 = 0.12f32 + 0.10f32 * clamp01(ents.score[i])
      // High-contrast 4-faction neon palette
      let mut cr: f32 = 0.15f32
      let mut cg: f32 = 0.90f32
      let mut cb: f32 = 1.00f32
      if fac == 1u64 {
        cr = 1.00f32
        cg = 0.68f32
        cb = 0.15f32
      } else if fac == 2u64 {
        cr = 0.22f32
        cg = 0.96f32
        cb = 0.45f32
      } else if fac == 3u64 {
        cr = 0.98f32
        cg = 0.28f32
        cb = 0.85f32
      }
      // Head splat + 2 short trail samples behind velocity vector
      for step in 0usize..3usize {
        let back: f32 = step as f32 * 0.0065f32
        let sx: f32 = clamp01(px - vx * back)
        let sy: f32 = clamp01(py - vy * back)
        let mut ix: usize = (sx * fw) as usize
        let mut iy: usize = (sy * fh) as usize
        if ix >= img_w {
          ix = img_w - 1usize
        }
        if iy >= img_h {
          iy = img_h - 1usize
        }
        let wgt: f32 = energy / (step + 1usize) as f32
        let p: usize = iy * img_w + ix
        acc_r[p] = acc_r[p] + cr * wgt
        acc_g[p] = acc_g[p] + cg * wgt
        acc_b[p] = acc_b[p] + cb * wgt
      }
    }
    // Filmic Reinhard tone-mapping -> crisp RGB8
    for p in 0usize..total_px {
      let tr: f32 = acc_r[p] / (1.0f32 + 0.55f32 * acc_r[p])
      let tg: f32 = acc_g[p] / (1.0f32 + 0.55f32 * acc_g[p])
      let tb: f32 = acc_b[p] / (1.0f32 + 0.55f32 * acc_b[p])
      let o: usize = p * 3usize
      out_rgb[o + 0usize] = to_u8(tr)
      out_rgb[o + 1usize] = to_u8(tg)
      out_rgb[o + 2usize] = to_u8(tb)
    }
  }
}

fn state_checksum_hot(ents: &Entity) -> f64 {
  let mut acc: f64 = 0.0f64
  for i in 0usize..ents.len {
    let idx_w: f64 = 1.0f64 + (i % 97usize + 1usize) as f64 * 0.013f64
    acc = acc + idx_w * (ents.px[i] as f64 * 1.13f64 + ents.py[i] as f64 * 2.27f64 + ents.vx[i] as f64 * 0.71f64 + ents.vy[i] as f64 * 0.89f64 + ents.score[i] as f64 * 0.37f64)
  }
  acc
}

fn state_checksum_cold(ents: &Entity) -> u64 {
  let mut acc: u64 = 14695981039346656037u64
  for i in 0usize..ents.len {
    let mix: u64 = (i as u64 + 1u64) * 6364136223846793005u64
    let lane: u64 = (ents.mesh_id[i] ^ mix) + ents.faction[i] * 1315423911u64 + ents.eid[i] as u64
    acc = (acc ^ lane) * 1099511628211u64
  }
  acc
}

fn cleanup_demo1(hr: i64, qtt_h: i64) {
  if hr >= 1i64 {
    let _rc_hr: i32 = hot_reload_close(hr)
  }
  qtt_gpu_shutdown()
  if qtt_h >= 1i64 {
    let _rc_q: i32 = qtt_free(qtt_h)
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

pub fn main() -> i32 {
  print_str("=== Phase v2 Flagship Demo 1: Real-Time Native Swarm + QTT GI + SB Tactical AI + <1ms Hot-Reload ===\n")
  // 1. Compress 64^3 x 4 L1-SH volumetric GI field with native QTT TT-SVD
  let qtt_h: i64 = qtt_compress_l1sh(64usize, 48usize, 0.002f64)
  if qtt_h < 1i64 {
    return 1i32
  }
  let qtt_cbytes: i64 = qtt_compressed_bytes(qtt_h)
  let qtt_dbytes: i64 = qtt_dense_bytes(qtt_h)
  if qtt_cbytes <= 0i64 || qtt_dbytes <= 0i64 {
    cleanup_demo1(0i64, qtt_h)
    return 2i32
  }
  let qtt_ratio: f64 = qtt_dbytes as f64 / qtt_cbytes as f64
  let qtt_err: f64 = qtt_rmse(qtt_h)
  print_str("[QTT 64^3x4 L1-SH] compression_ratio=")
  print_f64(qtt_ratio)
  print_str("[QTT 64^3x4 L1-SH] rmse=")
  print_f64(qtt_err)
  if !(qtt_ratio > 20.0f64) || !(qtt_err >= 0.0f64 && qtt_err < 0.001f64) {
    cleanup_demo1(0i64, qtt_h)
    return 2i32
  }
  let img_w: usize = 512usize
  let img_h: usize = 512usize
  let total_px: usize = img_w * img_h
  let n_ents: usize = 65536usize
  let n_squads: usize = 128usize
  let dt: f32 = 0.032f32
  region world {
    let mut ents = Entity::new(n_ents) in world
    let mut bg_luma = alloc<f32>(total_px) in world
    let mut frame_rgb = alloc<u8>(total_px * 3usize) in world
    // 2. Render QTT Volumetric GI Heatmap directly from Metal 3D hardware trilinear RGBA32Float
    let rc_hm: i32 = render_qtt_heatmap(qtt_h, img_w, img_h, frame_rgb, bg_luma)
    if rc_hm != 0i32 {
      cleanup_demo1(0i64, qtt_h)
      return 3i32
    }
    let rc_p0: i32 = save_ppm("demos/01_phase_swarm_engine/renders/qtt_gi_heatmap.ppm", "renders/qtt_gi_heatmap.ppm", "/tmp/phase_demo1/qtt_gi_heatmap.ppm", img_w, img_h, frame_rgb)
    if rc_p0 != 0i32 {
      cleanup_demo1(0i64, qtt_h)
      return 4i32
    }
    print_str("[Render] Wrote qtt_gi_heatmap.ppm (512x512 Metal 3D hardware trilinear GI)\n")
    // 3. Seed 65,536 deterministic swarm agents into SoA columns (hot + @cold)
    let mut rng: u64 = 1469598103934665603u64
    for i in 0usize..n_ents {
      rng = rng * 6364136223846793005u64 + 1442695040888963407u64
      let ux: f32 = (rng >> 40u64 & 65535u64) as f32 / 65535.0f32
      rng = rng * 6364136223846793005u64 + 1442695040888963407u64
      let uy: f32 = (rng >> 40u64 & 65535u64) as f32 / 65535.0f32
      ents.px[i] = 0.08f32 + 0.84f32 * ux
      ents.py[i] = 0.08f32 + 0.84f32 * uy
      ents.vx[i] = (ux - 0.5f32) * 0.2f32
      ents.vy[i] = (uy - 0.5f32) * 0.2f32
      ents.eid[i] = i as u32
      ents.score[i] = 0.5f32
      ents.mesh_id[i] = 100000u64 + (i % 16usize) as u64
      ents.faction[i] = (i & 3usize) as u64
    }
    // 4. Open native Phase Plugin V1 (`ai_v1_flank.dylib`), preferring local build paths ahead of /tmp
    let mut hr: i64 = hot_reload_open("demos/01_phase_swarm_engine/ai_v1_flank.dylib", &ents)
    if hr < 1i64 {
      hr = hot_reload_open("ai_v1_flank.dylib", &ents)
    }
    if hr < 1i64 {
      hr = hot_reload_open("/tmp/phase_demo1/ai_v1_flank.dylib", &ents)
    }
    if hr < 1i64 {
      cleanup_demo1(0i64, qtt_h)
      return 5i32
    }
    if hot_reload_epoch(hr) != 1u64 || hot_reload_plugin_version(hr) != 1u32 {
      cleanup_demo1(hr, qtt_h)
      return 6i32
    }
    print_str("[HotReload] Opened V1 ai_v1_flank.dylib (epoch=1, plugin_version=1)\n")
    // 5. Simulate 72 frames under V1 Flanking AI (each frame uses `region frame` O(1) arena!)
    let mut sb_us_samples = alloc<f64>(168usize) in world
    for f in 0usize..72usize {
      region frame {
        let mut dirty_b = alloc<i32>(3usize) in frame
        let mut sq_coords = alloc<f32>(n_squads * 4usize) in frame
        let mut sq_rgba = alloc<f32>(n_squads * 4usize) in frame
        let mut sq_gi = alloc<f32>(n_squads) in frame
        let mut stances = alloc<i32>(n_squads) in frame
        // Streaming 1 dirty 8^3 brick update + 128 squad Metal 3D GI probes
        dirty_b[0] = (f % 8usize) as i32
        dirty_b[1] = (f / 8usize % 8usize) as i32
        dirty_b[2] = 3i32
        for s in 0usize..n_squads {
          let lead: usize = s * 512usize
          sq_coords[s * 4usize + 0usize] = ents.px[lead]
          sq_coords[s * 4usize + 1usize] = ents.py[lead]
          sq_coords[s * 4usize + 2usize] = 0.42f32
          sq_coords[s * 4usize + 3usize] = 0.0f32
        }
        let dyn_gain: f32 = 0.92f32 + 0.16f32 * sin(f as f64 * 0.15f64) as f32
        let rc_g: i32 = qtt_metal_upload_sample(qtt_h, &dirty_b, 1usize, &sq_coords, &mut sq_rgba, n_squads, dyn_gain, 1i32)
        if rc_g != 0i32 {
          cleanup_demo1(hr, qtt_h)
          return 7i32
        }
        for s in 0usize..n_squads {
          sq_gi[s] = sq_rgba[s * 4usize]
        }
        // 128-squad quantum-inspired Symplectic Bifurcation tactical replan (< 1.3 ms!)
        let ts0: u64 = now_ns()
        let _e_sb: f64 = sb_replan_tactical(&sq_gi, &mut stances, n_squads, 60usize, f as u64, 42u64)
        let ts1: u64 = now_ns()
        sb_us_samples[f] = (ts1 - ts0) as f64 / 1000.0f64
        // Write tactical stance + GI light intensity into entity hot `score` column
        for s in 0usize..n_squads {
          let st_w: f32 = (stances[s] + 1i32) as f32 * 0.25f32 + sq_gi[s] * 0.20f32
          let base: usize = s * 512usize
          for k in 0usize..512usize {
            ents.score[base + k] = st_w
          }
        }
        // Execute live V1 plugin AI step over all 65,536 SoA entities
        let rc_step: i32 = hot_reload_step(hr, &mut ents, dt, f as u64)
        if rc_step != 0i32 {
          cleanup_demo1(hr, qtt_h)
          return 8i32
        }
      }
    }
    // Render `before_hotswap.ppm` showing V1 4-corner Flanking Pincer lanes
    render_swarm_frame(&ents, bg_luma, img_w, img_h, false, frame_rgb)
    let rc_p1: i32 = save_ppm("demos/01_phase_swarm_engine/renders/before_hotswap.ppm", "renders/before_hotswap.ppm", "/tmp/phase_demo1/before_hotswap.ppm", img_w, img_h, frame_rgb)
    if rc_p1 != 0i32 {
      cleanup_demo1(hr, qtt_h)
      return 9i32
    }
    print_str("[Render] Wrote before_hotswap.ppm (V1 Tactical Flanking Pincer AI)\n")
    // 6. Snapshot exact 65,536-entity index-mixed hot & @cold state checksums before swap
    let chk_hot_before: f64 = state_checksum_hot(&ents)
    let chk_cold_before: u64 = state_checksum_cold(&ents)
    // 7. Adversarial ABI test: MUST deterministically reject `ai_bad_abi.dylib` WITHOUT calling step_fn!
    // (-3 = PHASE_HR_ERR_DLOPEN missing file; -10..-15 = cryptographic/layout/field ABI mismatch)
    let mut rc_bad: i32 = hot_reload_swap(hr, "demos/01_phase_swarm_engine/ai_bad_abi.dylib")
    if rc_bad == -3i32 {
      rc_bad = hot_reload_swap(hr, "ai_bad_abi.dylib")
    }
    if rc_bad == -3i32 {
      rc_bad = hot_reload_swap(hr, "/tmp/phase_demo1/ai_bad_abi.dylib")
    }
    if rc_bad >= 0i32 {
      cleanup_demo1(hr, qtt_h)
      return 10i32
    }
    let bad_err: i32 = hot_reload_last_error(hr)
    if bad_err > -10i32 || bad_err < -15i32 {
      cleanup_demo1(hr, qtt_h)
      return 11i32
    }
    if hot_reload_epoch(hr) != 1u64 || hot_reload_plugin_version(hr) != 1u32 {
      cleanup_demo1(hr, qtt_h)
      return 12i32
    }
    print_str("[HotReload] Adversarial ai_bad_abi.dylib deterministically REJECTED, last_error=")
    print_i64(bad_err as i64)
    // 8. Live mid-simulation hot-swap: V1 Flanking -> V2 Vortex (< 1 ms, 100% live state preserved!)
    let mut rc_sw: i32 = hot_reload_swap(hr, "demos/01_phase_swarm_engine/ai_v2_vortex.dylib")
    if rc_sw < 0i32 {
      rc_sw = hot_reload_swap(hr, "ai_v2_vortex.dylib")
    }
    if rc_sw < 0i32 {
      rc_sw = hot_reload_swap(hr, "/tmp/phase_demo1/ai_v2_vortex.dylib")
    }
    if rc_sw != 0i32 {
      cleanup_demo1(hr, qtt_h)
      return 13i32
    }
    let swap_us: f64 = hot_reload_last_swap_us(hr)
    if hot_reload_epoch(hr) != 2u64 || hot_reload_plugin_version(hr) != 2u32 {
      cleanup_demo1(hr, qtt_h)
      return 14i32
    }
    let chk_hot_after: f64 = state_checksum_hot(&ents)
    let chk_cold_after: u64 = state_checksum_cold(&ents)
    let state_drift: f64 = if chk_hot_after > chk_hot_before {
      chk_hot_after - chk_hot_before
    } else {
      chk_hot_before - chk_hot_after
    }
    if !(state_drift == 0.0f64) || chk_cold_after != chk_cold_before {
      cleanup_demo1(hr, qtt_h)
      return 15i32
    }
    print_str("[HotReload] LIVE V1 -> V2 swap_us=")
    print_f64(swap_us)
    print_str("[HotReload] state_preservation_drift=")
    print_f64(state_drift)
    // 9. Steady-state 96-frame V2 Vortex simulation with full per-frame timing (measure last 64 frames)
    let mut frame_ms = alloc<f64>(64usize) in world
    for f in 0usize..96usize {
      let tf0: u64 = now_ns()
      region frame {
        let mut dirty_b = alloc<i32>(3usize) in frame
        let mut sq_coords = alloc<f32>(n_squads * 4usize) in frame
        let mut sq_rgba = alloc<f32>(n_squads * 4usize) in frame
        let mut sq_gi = alloc<f32>(n_squads) in frame
        let mut stances = alloc<i32>(n_squads) in frame
        dirty_b[0] = ((f + 3usize) % 8usize) as i32
        dirty_b[1] = ((f + 3usize) / 8usize % 8usize) as i32
        dirty_b[2] = 3i32
        for s in 0usize..n_squads {
          let lead: usize = s * 512usize
          sq_coords[s * 4usize + 0usize] = ents.px[lead]
          sq_coords[s * 4usize + 1usize] = ents.py[lead]
          sq_coords[s * 4usize + 2usize] = 0.42f32
          sq_coords[s * 4usize + 3usize] = 0.0f32
        }
        let dyn_gain: f32 = 0.92f32 + 0.16f32 * cos(f as f64 * 0.12f64) as f32
        let rc_g: i32 = qtt_metal_upload_sample(qtt_h, &dirty_b, 1usize, &sq_coords, &mut sq_rgba, n_squads, dyn_gain, 1i32)
        if rc_g != 0i32 {
          cleanup_demo1(hr, qtt_h)
          return 16i32
        }
        for s in 0usize..n_squads {
          sq_gi[s] = sq_rgba[s * 4usize]
        }
        let ts0: u64 = now_ns()
        let _e_sb: f64 = sb_replan_tactical(&sq_gi, &mut stances, n_squads, 60usize, (f + 72usize) as u64, 42u64)
        let ts1: u64 = now_ns()
        sb_us_samples[72usize + f] = (ts1 - ts0) as f64 / 1000.0f64
        for s in 0usize..n_squads {
          let st_w: f32 = (stances[s] + 1i32) as f32 * 0.25f32 + sq_gi[s] * 0.20f32
          let base: usize = s * 512usize
          for k in 0usize..512usize {
            ents.score[base + k] = st_w
          }
        }
        let rc_step: i32 = hot_reload_step(hr, &mut ents, dt, (f + 72usize) as u64)
        if rc_step != 0i32 {
          cleanup_demo1(hr, qtt_h)
          return 17i32
        }
      }
      let tf1: u64 = now_ns()
      if f >= 32usize {
        frame_ms[f - 32usize] = (tf1 - tf0) as f64 / 1000000.0f64
      }
    }
    // Render `after_hotswap.ppm` showing the exact same swarm coiled into Twin-Spiral Vortex Rings
    render_swarm_frame(&ents, bg_luma, img_w, img_h, true, frame_rgb)
    let rc_p2: i32 = save_ppm("demos/01_phase_swarm_engine/renders/after_hotswap.ppm", "renders/after_hotswap.ppm", "/tmp/phase_demo1/after_hotswap.ppm", img_w, img_h, frame_rgb)
    if rc_p2 != 0i32 {
      cleanup_demo1(hr, qtt_h)
      return 18i32
    }
    print_str("[Render] Wrote after_hotswap.ppm (V2 Twin-Spiral Vortex AI)\n")
    // Verify cold columns remained untouched through all 168 simulation frames + live swap
    if state_checksum_cold(&ents) != chk_cold_before {
      cleanup_demo1(hr, qtt_h)
      return 19i32
    }
    sort_f64(frame_ms, 64usize)
    sort_f64(sb_us_samples, 168usize)
    let p50_ms: f64 = frame_ms[31]
    let p95_ms: f64 = frame_ms[60]
    let fps_p50: f64 = 1000.0f64 / p50_ms
    let sb_p50_us: f64 = sb_us_samples[83]
    let sb_p95_us: f64 = sb_us_samples[159]
    print_str("[Perf] steady_state_p50_ms=")
    print_f64(p50_ms)
    print_str("[Perf] steady_state_p95_ms=")
    print_f64(p95_ms)
    print_str("[Perf] steady_state_fps_p50=")
    print_f64(fps_p50)
    print_str("[Perf] sb_128squad_p50_us=")
    print_f64(sb_p50_us)
    print_str("[Perf] sb_128squad_p95_us=")
    print_f64(sb_p95_us)
    let rc_cl: i32 = hot_reload_close(hr)
    if rc_cl != 0i32 {
      cleanup_demo1(0i64, qtt_h)
      return 20i32
    }
  }
  qtt_gpu_shutdown()
  let rc_qf: i32 = qtt_free(qtt_h)
  if rc_qf != 0i32 {
    return 21i32
  }
  let sb_la: i64 = sb_live_allocs()
  let qtt_la: i64 = qtt_live_allocs()
  let hr_la: i64 = hot_reload_live_allocs()
  print_str("[Memory] live_allocs (sb, qtt, hot_reload): ")
  print_i64(sb_la)
  print_i64(qtt_la)
  print_i64(hr_la)
  if sb_la != 0i64 || sb_live_bytes() != 0i64 {
    return 22i32
  }
  if qtt_la != 0i64 || qtt_live_bytes() != 0i64 {
    return 23i32
  }
  if hr_la != 0i64 || hot_reload_live_bytes() != 0i64 {
    return 24i32
  }
  print_str("=== DEMO 1 PASSED ===\n")
  0i32
}
