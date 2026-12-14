# Flagship Demo 7 — `PhaseCraft` (3D Voxel Game Engine Rewrite)

**100% Pure Native Phase (`ZERO extern "C"`)** — rewriting a realistic Minecraft-style 32×32-chunk (`16,777,216`-voxel) OOP voxel game engine with 3D BFS skylight/torchlight, 2D greedy face-culled chunk meshing, live 161-detonation TNT chain-reaction cratering, 32,768 blocky mobs, and a parallel `1280×720` 3D Amanatides-Woo DDA voxel raycaster using native **`write_bytes`** binary file I/O.

---

## Visual Showcase (100% Rendered by Pure Native Phase via `write_bytes`)

| Full 3D Voxel World (`1280×720`) | Split-Screen BEFORE vs AFTER (`1280×720`) |
|---|---|
| ![PhaseCraft 3D World](renders/phasecraft_3d_world.png) | ![PhaseCraft Before vs After](renders/phasecraft_before_after.png) |

- **60 FPS Split-Screen H.264 Video**: `phasecraft_laggy_vs_phase_60fps.mp4` (`1280×720`, `60 FPS`, `360` live-rendered frames showing sweeping camera orbit, Hero TNT blast freeze on BEFORE vs locked 60 FPS on AFTER; stored outside Git due to binary video size).

---

## Measured Apple M5 Pro Benchmarks (15-Core ARM64, macOS)

All full-world runs execute the **100% symmetric 72-frame workload** (`8` warmup + `64` timed frames, `16,777,216` voxels, `161` TNT detonations, `2,532` dirty chunk relights/remeshes, `475,907` real packed 64-bit `MeshQuad` entries stored in chunk buffers, matched pruned BFS seeding & interior chunk-local face lookup in BOTH BEFORE and AFTER, `32,768` mobs × `4` physics substeps/frame) and verify **5/5 bit-exact 64-bit FNV-1a checksums (`0` drift)**:

| Engine | World Init (`1,024` chunks) | Mean Frame (FPS) | Steady P50 | TNT Spike P95 (`161` blasts) | 5/5 Parity |
|---|---:|---:|---:|---:|---|
| **Python 3.9** (`phasecraft_before_py.py`, 1-chunk + 32K mob probe) | ~6,656 ms (est.) | `202.1 ms` (`4.95 FPS`, est.) | `202.1 ms` | `1,215.6 ms` (`0.82 FPS`, est.) | `hero_h=20` |
| **Node.js V8 OOP** (`phasecraft_before_node.mjs`, ST, symmetric) | `859.48 ms` | `21.724 ms` (`46.0 FPS`) | `4.911 ms` | `80.324 ms` (`12.4 FPS`) | **5/5 EXACT** |
| **C++20 OOP `-O3`** (`phasecraft_before_oop.cpp`, ST, `-ffp-contract=off`, symmetric) | `426.35 ms` | `11.739 ms` (`85.2 FPS`) | `2.387 ms` | `44.592 ms` (`22.4 FPS`) | **5/5 EXACT** |
| **PhaseCraft Phase v2** (`phasecraft_phase.ph`, Release `--opt-level 3`) | **`46.1–51.4 ms`** | **`2.22–2.24 ms` (`446–451 FPS`)** | **`0.92–0.93 ms`** | **`6.85–7.69 ms` (`130–146 FPS`)** | **5/5 EXACT** |
| **PhaseCraft Phase v2 (ASan+UBSan)** (`--sanitize`) | `77.81 ms` | `3.368 ms` (`296.9 FPS`) | `1.424 ms` | `12.089 ms` (`82.7 FPS`) | **5/5 EXACT** |
| **PhaseCraft Phase v2 (TSan)** (`-fsanitize=thread`, `0` races) | `52.75 ms` | `2.304 ms` (`434.1 FPS`) | `0.951 ms` | `9.026 ms` (`110.8 FPS`) | **5/5 EXACT** |

**Key Speedups (Pure Native Phase v2 vs Symmetric `-O3` C++20 OOP):**
- **World Generation + Initial 2-Pass BFS Light + Real Packed Greedy Mesh**: **`8.3×–9.2×`** faster (`426.35 ms` -> `46.14–51.36 ms`)
- **Mean Frame Rate**: **`5.2×–5.3×`** faster (`85.2 FPS` -> `446.0–451.2 FPS`)
- **TNT Chain-Reaction Spike P95**: **`5.8×–6.5×`** faster (`44.59 ms` / `22.4 FPS` hitch -> **`6.85–7.69 ms` / `130–146 FPS`**, more than **2× under** the `16.67 ms` 60 FPS frame budget, with **genuine `0` per-frame heap/region allocations** via persistent hoisted worker pools and disjoint `&mut pool[k * S .. (k + 1) * S]` `par for` subslices!)
- **Full `1280×720` + Twin `640×720` Software 3D DDA Raycast**: `90–96 ms` on 15 cores, saved via native `write_bytes` (`2,764,816` bytes each, `ZERO extern "C"`).

---

## Bit-Exact 5-Hash Canonical Parity Vector (`0` Drift)

Verified identically across `phasecraft_before_oop.cpp`, `phasecraft_before_node.mjs`, `phasecraft_phase.ph` (Release), `phasecraft_phase.ph` (ASan+UBSan), and `phasecraft_phase.ph` (TSan):

| Checksum | Canonical 64-Bit FNV-1a Hex | Hi / Lo Unsigned 32-Bit |
|---|---|---|
| `voxel_hash` (`16,777,216` blocks) | `0xeae00a0e48f354af` | `3940551182` / `1223906479` |
| `light_hash` (`16,777,216` sky\|blk nibbles) | `0xa4a84adc9d269a3b` | `2762492636` / `2636552763` |
| `mesh_hash` (`475,907` packed 64-bit quads) | `0xd985b4f4bf1cc83f` | `3649418484` / `3206334527` |
| `mob_hot_hash` (`32,768` × 7 FP32 cols) | `0x6673ac7dcff4b3cb` | `1718856829` / `3488920523` |
| `mob_cold_hash` (`32,768` `@cold` cols) | `0xc52b9f734bbd2325` | `3307970419` / `1270686501` |

---

## Architecture Highlights (Why Phase Crushes OOP Voxel Stutter)

1. **Chunk-Major Bit-Packed Memory (`16 KiB` blocks + `16 KiB` light per chunk)**: Replaces OOP `std::unordered_map<uint64_t, unique_ptr<Chunk>>` + 16B `Block` structs (`256 KiB`/chunk, overflowing L1) with flat chunk-major `u8` slabs.
2. **Zero Per-Frame Allocations via Hoisted Persistent Worker Pools**: All BFS ring-queue slabs (`light_q_pool`, with explicit `(tail - head) < 16384` ring bounds), greedy-mesh masks (`mask_y_pool`, `mask_side_pool`), packed 64-bit `MeshQuad` buffers (`quad_scr_pool`, `world_quad_buf`), and TNT scratch queues are allocated once in `region world` and sliced into provably disjoint per-chunk partitions `&mut pool[k * S .. (k + 1) * S]` inside `par for`.
3. **Coarse-Grained `#tile(15) par for`**: Fans out dirty chunk relights (`16..130` chunks), parallel double-buffered light commit, 2D greedy meshing + quad commit, 32,768-mob SoA ticks, and `1280×720` raycasting across all 15 Apple M5 Pro cores with compile-time `[E_PAR_ALIAS]` data-race freedom (`0` TSan races).
4. **Native `soa table MobSwarm`**: Separates `32 B` hot physics columns (`px..flags`) from `128 B` `@cold` metadata columns (`cold0..cold15`) so mob ticks stream contiguous cache lines without touching cold metadata.
5. **Native Zero-`extern "C"` Binary I/O (`write_bytes` & `write_stdout_bytes`)**: Writes binary `P6` PPM frames directly from region-scoped byte slices and streams live 60 FPS RGB24 frames cleanly with bounds/null safety.
6. **V2.6B Visual & Polish Fixes**: Wooden lakeside bridge anchored dry-to-dry (`x=224..263`) with oak pilings, cobblestone watchtower grounded on dry east headland `(270, 268)`, `±0.4` 4-corner flat-slope & dry-ground mob placement, smooth value-noise mountain transition replacing `((wx+wz)&3)`, inland hero TNT crater `(254, 239)`, and `phasec fmt --check` clean formatting.

---

## Reproducible Commands

```bash
# 1. Pure Native Phase (Release + 5/5 bit-exact self-check + PPM renders via write_bytes)
target/release/phasec fmt --check \
  demos/07_phasecraft_voxel_rewrite/phasecraft_phase.ph
target/release/phasec build --opt-level 3 \
  demos/07_phasecraft_voxel_rewrite/phasecraft_phase.ph \
  -o /tmp/phasecraft_phase_rel
/tmp/phasecraft_phase_rel

# 2. Pure Native Phase (ASan + UBSan verification)
target/release/phasec build --sanitize \
  demos/07_phasecraft_voxel_rewrite/phasecraft_phase.ph \
  -o /tmp/phasecraft_phase_asan
ASAN_OPTIONS=symbolize=0:detect_leaks=0 \
  /tmp/phasecraft_phase_asan

# 3. BEFORE Baselines (Symmetric C++20 OOP, Node.js V8, Python 3)
clang++ -std=c++20 -O3 -mcpu=native -ffp-contract=off \
  demos/07_phasecraft_voxel_rewrite/phasecraft_before_oop.cpp \
  -o /tmp/phasecraft_before_oop
/tmp/phasecraft_before_oop

node demos/07_phasecraft_voxel_rewrite/phasecraft_before_node.mjs
python3 demos/07_phasecraft_voxel_rewrite/phasecraft_before_py.py
```
