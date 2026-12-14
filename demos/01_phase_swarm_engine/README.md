# Phase v2 Flagship Demo 1 — Real-Time Native Swarm + QTT Volumetric GI + Symplectic Tactical AI + Live `< 1 ms` Hot-Reload Engine

A complete, self-contained **65,536-entity real-time simulation & hot-reload engine** written in **100% pure native Phase** (`ZERO extern "C"` declarations across both host and `.dylib` plugins), compiled natively by `phasec` on Apple M5 Pro.

## Capabilities Demonstrated

1. **Cacheline-Aligned Hot/Cold `soa table Entity` + O(1) `region frame` Arenas**:
   - `soa table Entity { px: f32, py: f32, vx: f32, vy: f32, eid: u32, score: f32, @cold mesh_id: u64, @cold faction: u64 }` (`N = 65,536` agents, 128-byte aligned columns; hot loops never touch `@cold` columns).
   - Per-frame scratch (`dirty_b`, `sq_coords`, `sq_rgba`, `sq_gi`, `stances`) lives in deterministic O(1) bump-reset `region frame { ... }` blocks.
2. **Native Octree-QTT Volumetric Global Illumination + Metal 3D Hardware Trilinear**:
   - `qtt_compress_l1sh(64, 48, 0.002)` achieves **`37.86x` compression** on `64^3 x 4` L1-SH volumetric GI with **`RMSE = 3.38e-4`** (`< 0.001`).
   - Streams dirty `8^3` brick updates directly into Metal 3D `RGBA32Float` and queries 128 live squad GI probes per frame via `qtt_metal_upload_sample`.
3. **Quantum-Inspired Symplectic Bifurcation Tactical AI (`sb_replan_tactical`)**:
   - Optimizes 128 tactical squad formations (512 Ising spins, 60 symplectic steps) live inside the frame loop with **`p50 = 767 us` (`0.767 ms`), `p95 = 869 us` (`0.869 ms`)** across all 168 frames (well under the `< 1.3 ms` budget), feeding stances directly into entity hot scores.
4. **Native ABI-Hashed Live Hot-Reload (`phasec build --dylib`, `< 1 ms`, 0% State Loss)**:
   - Plugins (`ai_v1_flank.ph`, `ai_v2_vortex.ph`, `ai_bad_abi.ph`) compile to pure CPU/NEON `.dylib`s (verified via `otool -L`: links ONLY `libSystem.B.dylib`, ZERO Metal/Foundation/Accelerate).
   - Adversarial plugin (`ai_bad_abi.ph`, shifted column + toggled `@cold`) is deterministically **REJECTED (`last_error = -11`)** by SHA-256 + CRC-32C SoA ABI validation BEFORE invoking `phase_plugin_step`.
   - Live mid-simulation swap from **`ai_v1_flank.dylib` -> `ai_v2_vortex.dylib`** completes in **`578 us` (`0.578 ms`)** with **`0.0` drift** on index-mixed hot and `@cold` checksums across all 65,536 entity columns (local `.dylib` paths preferred ahead of `/tmp/phase_demo1/`, `NaN`-guarded clamping/indexing, and full resource cleanup on every exit path).
5. **Measured Apple M5 Pro Steady-State Performance & Visual Renders**:
   - Full steady-state frame (Metal 3D dirty-brick QTT GI + 128-squad SB replan + 65,536-entity SoA plugin step in `region frame`): **p50 = `1.082 ms` (`924 FPS`)**, **p95 = `1.264 ms`** (`2.3x` faster than the `< 2.5 ms` / `400+ FPS` budget!).
   - Visual renders generated directly via native `write_ppm` and converted with `sips`:
     - [`renders/qtt_gi_heatmap.png`](renders/qtt_gi_heatmap.png) — `512x512` Metal 3D hardware trilinear L1-SH volumetric GI slice
     - [`renders/before_hotswap.png`](renders/before_hotswap.png) — V1 Tactical 4-Corner Flanking Pincer AI
     - [`renders/after_hotswap.png`](renders/after_hotswap.png) — V2 Twin-Spiral Harmonic Vortex AI (live swapped mid-sim!)

*Verification receipts: `phasec check` PASS (4/4), `phasec fmt --check` PASS (4/4), `phasec verify` VERIFIED (`0` unproven contracts; `10/10` plugin bounds checks statically elided; `32` host bounds checks elided), `phasec build --sanitize` (ASan + UBSan on BOTH host and all 3 `.dylib`s) CLEAN (`0` errors, `588 us` swap), ThreadSanitizer (`-fsanitize=thread`) CLEAN (`0` data races), deterministic allocation balance `sb_live_allocs = 0, qtt_live_allocs = 0, hot_reload_live_allocs = 0`.*

## Reproduce

```bash
mkdir -p /tmp/phase_demo1
target/release/phasec build --dylib --opt-level 3 demos/01_phase_swarm_engine/ai_v1_flank.ph -o /tmp/phase_demo1/ai_v1_flank.dylib
target/release/phasec build --dylib --opt-level 3 demos/01_phase_swarm_engine/ai_v2_vortex.ph -o /tmp/phase_demo1/ai_v2_vortex.dylib
target/release/phasec build --dylib --opt-level 3 demos/01_phase_swarm_engine/ai_bad_abi.ph -o /tmp/phase_demo1/ai_bad_abi.dylib
target/release/phasec build --opt-level 3 demos/01_phase_swarm_engine/main.ph -o /tmp/phase_demo1/swarm_engine
/tmp/phase_demo1/swarm_engine
sips -s format png demos/01_phase_swarm_engine/renders/qtt_gi_heatmap.ppm --out demos/01_phase_swarm_engine/renders/qtt_gi_heatmap.png
sips -s format png demos/01_phase_swarm_engine/renders/before_hotswap.ppm --out demos/01_phase_swarm_engine/renders/before_hotswap.png
sips -s format png demos/01_phase_swarm_engine/renders/after_hotswap.ppm --out demos/01_phase_swarm_engine/renders/after_hotswap.png
```
