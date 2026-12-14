# Demo 13 Report — Live `< 1 ms` `.dylib` Hot-Reload inside 100% Pure-`.ph` Metal PBR 3D Drift Engine

**100% Pure Native Phase (`.ph`) — ZERO `extern "C"`, ZERO External `.metal` File, ZERO C/Objective-C Harness.**

## 1. Architecture & Hot-Swappable World Modules
During a single continuous 10-second (`600`-frame @ `60 FPS`, `1280×720`) 3D Metal PBR drive, the pure-`.ph` host (`phase_live_3d_hotreload.ph`) swaps live Pacejka vehicle physics and Metal PBR atmosphere/lighting/material presets mid-drive across three compiled `.dylib` modules sharing a compiler-reflected `26`-field `soa table DriftWorld` (verified via Castagnoli CRC-32C + FIPS 180-4 SHA-256 on every `hot_reload_open` / `hot_reload_swap`):

| Stage | Frames (`t`) | Pure-`.ph` `.dylib` Module | Physics & Visual World Preset |
|---|---|---|---|
| **Epoch 1 (V1)** | `0..199` (`0.00s–3.33s`) | `world_v1_sunset.ph` (`PHASE_PLUGIN_VERSION = 1`) | Warm Sunset Dusk Canyon (`mu = 1.24`), blazing dusk sun, sandstone cliffs, dry canyon asphalt |
| **Live Swap #1** | Frame `200` (`3.33s`) | `hot_reload_swap(hr, world_v2_aurora_ice.dylib)` | **Live `< 1 ms` swap (`0.618–0.757 ms`)**, `0.0` kinematic drift across all 4 cars + `@cold` checksum |
| **Epoch 2 (V2)** | `200..399` (`3.33s–6.67s`) | `world_v2_aurora_ice.ph` (`PHASE_PLUGIN_VERSION = 2`) | Midnight Aurora Ice Sheet (`mu = 0.62`), emerald/violet Borealis curtains, mirror glacier ice, wide `19°` ice drift |
| **Live Swap #2** | Frame `400` (`6.67s`) | `hot_reload_swap(hr, world_v3_quantum_warp.dylib)` | **Live `< 1 ms` swap (`0.670–0.780 ms`)**, `0.0` kinematic drift across all 4 cars + `@cold` checksum |
| **Epoch 3 (V3)** | `400..599` (`6.67s–10.00s`) | `world_v3_quantum_warp.ph` (`PHASE_PLUGIN_VERSION = 3`) | Neon Cyan/Magenta Quantum Warp Tunnel (`mu = 1.38`), luminous warp arches, holographic grid deck, superposed boost trails (`240.99 km/h`) |

## 2. Measured Apple M5 Pro Receipts (`1280×720`, 600-Frame Continuous Drive)

Measured on Apple M5 Pro (`15`-core ARM64, macOS, `Apple clang 21.0.0`, `-mcpu=native`), 3 warm Release `--opt-level 3` runs + ASan+UBSan + TSan:

| Build Profile | `V1` Open (`us`) | Live Swap `V1->V2` (`us`) | Live Swap `V2->V3` (`us`) | Kinematic Drift | `p50` / `p95` / `max` Frame | Mean FPS | Dropped (`>16.67 ms`) | Live Allocs / Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Release `--opt-level 3` (Run 1)** | `631` | **`618`** | **`780`** | **`0.0` / `0.0`** | `8.11 / 8.90 / 9.14 ms` | **`148.85 FPS`** | **`0 / 600`** | **`0` / `0`** |
| **Release `--opt-level 3` (Run 2)** | `709` | **`757`** | **`670`** | **`0.0` / `0.0`** | `8.29 / 9.10 / 9.47 ms` | **`145.71 FPS`** | **`0 / 600`** | **`0` / `0`** |
| **Release `--opt-level 3` (Run 3)** | `650` | **`726`** | **`690`** | **`0.0` / `0.0`** | `8.46 / 9.27 / 9.57 ms` | **`143.21 FPS`** | **`0 / 600`** | **`0` / `0`** |
| **Release 3-Run Median** | **`650 us`** | **`726 us`** | **`690 us`** | **`0.0` / `0.0`** | **`8.29 / 9.10 / 9.47 ms`** | **`145.71 FPS`** | **`0 / 600`** | **`0` / `0`** |
| **ASan+UBSan (`--sanitize`)** *(host + all 3 `.dylib`s)* | `694` | **`824`** | **`682`** | **`0.0` / `0.0`** | `7.96 / 8.75 / 9.18 ms` | **`151.04 FPS`** | **`0 / 600`** | **`0` / `0`** |
| **TSan (`-fsanitize=thread`)** *(host + all 3 `.dylib`s)* | `6,176` | `6,164` | `5,987` | **`0.0` / `0.0`** | `8.13 / 8.97 / 19.67 ms` | **`146.49 FPS`** | `1 / 600` *(TSan `dlopen`)* | **`0` / `0`** |

- **Peak RSS (`/usr/bin/time -l`, Release)**: **`19.55 MiB`** (`20,496,384` bytes; `peak memory footprint = 56.34 MiB` including Metal shared buffers).
- **Final Kinematics**: `final_hero_kmh = 240.99 km/h`, `final_drift_score = 4,786.65`, `@cold` (`car_id`, `chassis_hash`) checksum bit-exact across all `600` frames and both swaps.
- **Honest Staging & Cold-Cache Notes**:
  - The `< 1 ms` Release/ASan timings above (`618–824 us`) reflect standard SSD `/tmp` staging (`~35 KB` transient `.dylib` unlinked immediately on `dlclose`/exit) after macOS `AMFI`/`syspolicyd` has cached the freshly compiled binary's ad-hoc CDHash.
  - On the very first execution immediately after compiling a brand-new Mach-O `.dylib`, macOS `syspolicyd` performs a one-time cold signature scan (`~42–202 ms`); staging onto a spinning external USB HDD `TMPDIR` adds `~400–750 us` of write overhead (`1,047–1,408 us` warm).

## 3. Direct `.ph` `write_stdout_bytes` -> 10s 60 FPS MP4 & Visual Keyframes
- **Streaming Pipeline**: `phase_live_3d_hotreload --stream | rgb2mp4 renders/phase_live_3d_hotreload_60fps.mp4 1280 720 60`
  - Streams `600 × 1280 × 720 × 3` (`1,658,880,000` raw RGB24 bytes) directly from `.ph` via `write_stdout_bytes` into VideoToolbox H.264 encode in **`5.885s` (`101.96 effective FPS` — `1.70x` faster than real-time)**.
  - Verified playable via `file` (`ISO Media, MP4 v2 [ISO 14496-14]`) and Apple `AVFoundation` (`playable=true, duration=10.000s, size=1280x720, fps=60.00, bitrate=15.91 Mbps, tracks=1`).
  - Video file size is `19 MB` (`*.mp4` is ignored by `.gitignore` to keep the Git repository `< 5 MB` per tracked file; external render archive preserved alongside the tracked PNG keyframes).
- **Tracked Visual Keyframes (`renders/`, visually verified pixel-by-pixel)**:
  - `renders/v1_sunset.png` (`574 KB`, Frame `157/600`): Warm sunset dusk canyon, `DYLIB LOAD: 631.0 US  EP:1  ABI:OK`, `GRIP: 1.24`, `60FPS 0DROP`.
  - `renders/v2_aurora_ice.png` (`746 KB`, Frame `259/600`): Midnight emerald/violet Aurora Borealis ice sheet, `SWAP V1>V2: 618.0 US  EP:2  0DRIFT`, `SLIP: 19 DEG`, `GRIP: 0.62`, `60FPS 0DROP`.
  - `renders/v3_quantum_warp.png` (`616 KB`, Frame `469/600`): Neon cyan/magenta Quantum Warp tunnel + superposed boost trails, `SWAP V2>V3: 780.0 US  EP:3  0DRIFT`, `KMH: 220`, `GRIP: 1.38`, `60FPS 0DROP`.
- **Multi-View 360° Visual Inspection (`--multiview`)**: Inspected Rear 3/4 (V1), Front 3/4 (V2, smoked-mirror front windshield + LED headlights + wheel grounding), Low Side Profile (V3), and Aerial Bird's-Eye (V3 4-car tandem spacing & tunnel curvature) — confirmed zero floating wheels, zero road starfield speckles, zero car overlap, and clean non-overlapping HUD panels.
- **Encoded MP4 Swap-Boundary Frame Continuity**: Decoded exact frames `199 -> 200` (`V1 -> V2`) and `399 -> 400` (`V2 -> V3`) directly from `renders/phase_live_3d_hotreload_60fps.mp4` via Apple `AVFoundation` and visually verified zero visual glitching, exact continuous car trajectories, and immediate live HUD swap-latency updates (`652.0 us`, `862.0 us`).

## 4. Verification Gate
- `phasec fmt --check` & `phasec check`: **PASS** (`4/4` files: `phase_live_3d_hotreload.ph`, `world_v1_sunset.ph`, `world_v2_aurora_ice.ph`, `world_v3_quantum_warp.ph`).
- **Release (`--opt-level 3`)**: **PASS** (`618–780 us` live swaps, `143.2–148.9 FPS`, `0/600` dropped frames, `0.0` drift).
- **Adversarial ABI-Mismatch Rejection**: **PASS** (compiled schema-mismatched `world_bad_abi.dylib` against Demo 13's `26`-field `DriftWorld`; `hot_reload_swap` cleanly returned `< 0` while preserving active V1 epoch/version, `0.0` kinematic drift, and `0` live allocs/bytes).
- **ASan+UBSan (`--sanitize`, `ASAN_OPTIONS=symbolize=0:detect_leaks=0`)**: **PASS** (`0` ASan/UBSan errors on host + all 3 `.dylib`s; LSan disabled via `detect_leaks=0`).
- **TSan (`-fsanitize=thread` + LLVM `sanitize_thread` on host + all 3 `.dylib`s via `phasec emit-ir --dylib`, `TSAN_OPTIONS=symbolize=0:halt_on_error=1`)**: **PASS** (`0` data races).
- **Deterministic Zero-Leak Gate**: `hot_reload_live_allocs() == 0 && hot_reload_live_bytes() == 0 && gpu_gfx_live_allocs() == 0`: **PASS**.
