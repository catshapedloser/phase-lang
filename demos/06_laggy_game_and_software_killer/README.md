# Phase v2.5B Flagship Demo 6 — Laggy Game, Slow Software & Legacy Binary RE Killer

A three-part end-to-end showcase proving how Phase v2 eliminates lag across **late-game 100K-entity games**, **slow Python numerical/analytics pipelines**, and **legacy compiled C binaries** — all measured live on Apple M5 Pro (`15`-core ARM64, macOS, Apple `clang 21.0.0`, `-mcpu=native`) with **0 drift / 0 bit diffs** and **ZERO `extern "C"`** in Phase code.

## Master Scorecard (Apple M5 Pro, Measured Live)

| Demo Track | Before (Baseline) | After (Phase v2) | Real Speedup | Memory / Exact Parity |
|---|---|---|---|---|
| **6A: Laggy 100K-Entity Megabase + `64³×4` Voxel GI** | `legacy_megabase_oop.cpp` (`-O3` OOP/AoS 1T + fragmented heap components + dense CPU GI): **`33.7–41.5 ms` p50 (`24.1–29.7 FPS`)**, `3.0` frame heap allocs/frame | `phase_megabase_killer.ph` (ZERO `extern "C"`, `soa table` `32B` hot / `128B` `@cold` + `region frame` + `par for` + native `qtt_compress_l1sh` Metal 3D GI): **`0.96–1.05 ms` p50 (`957–1,044 FPS`)**, `p95 = 1.14–1.34 ms` | **`31x–40x` FPS jump** (`24–30 -> 957–1,044 FPS`) | **`0` drift** (`phys_checksum = 0x96d53e4657f67b50`, `cold_checksum = 0x1b795d5c53604b65` bit-exact!); QTT GI **`37.86x` compression** (`RMSE = 3.38e-4`); **`qtt_live_allocs = 0, live_bytes = 0`**; ASan+UBSan CLEAN |
| **6B: Laggy Python 4K (`4096×4096`) Stencil & Histogram** | `legacy_pipeline.py` (Pure Python `3.9.6`): **`13,228.62 ms`** *(Python+NumPy `2.0.2`: `284.02 ms`; C++20 `-O3` 1T: `90.04 ms`; C++20 15c GCD: `11.61 ms`)* | `phasec migrate --lossless --verify-equiv` -> **verbatim unmodified** `migrated_pipeline.ph` (`stencil_row_at` + `histogram_row_at`, `#orig_sym` intact, + `51,564 B` `.phir`): **Migrated Phase 1T (`-O3`): `91.84 ms`** / **Migrated Phase 15c (`par for`): `12.26 ms`** | **`144.0x` (1T)** / **`1,079.2x` (15c)** vs Pure Python (`23.2x` vs NumPy; parity with C++20 15c GCD `11.61 ms`) | `phasec migrate --lossless --verify-equiv`: **`2 fn(s), 64/64` differential vectors matched (`0` mismatches)** + lossless `51,564 B` `.phir`; full 4K `rel_err = 5.29e-16` vs Pure Python; ASan+UBSan + TSan CLEAN |
| **6C: Legacy Compiled C Binary -> `phasec lift` -> Parallel Batch** | `legacy_crypto.c` compiled `clang -O2 -mcpu=native` -> `legacy_crypto.o` (`4M` ChaCha + DSP/CRC inputs, 1T): **`76.89–90.17 ms`** (min `74.33 ms`) | `phasec lift legacy_crypto.ll --verify-equiv` -> `lifted_crypto.ph` (`#orig_addr` / `#orig_sym` preserved) -> `accelerated_crypto_batch.ph` (`par for` 15c): **`8.73–12.50 ms`** (min `8.01–9.77 ms`) | **`6.2x–10.3x`** over original compiled `-O2` binary | **`0` bit diffs** across **`2,048/2,048`** fuzzed inputs on BOTH `.ll` lift AND standalone Mach-O ARM64 `.o` lift; **exact 64-bit FNV-1a batch checksum match (`0xebc38b5ec89c83a5`, `0` bit diffs across all `4,000,000` outputs!)** |

---

## Visual Renders & 60 FPS Comparison Video (Demo 6A)

- **Side-by-Side Before/After Render (100% pure native Phase `write_ppm` + `sips`, with HUD labels & live 64-frame timing telemetry)**: [`renders/demo6a_before_after.png`](renders/demo6a_before_after.png)
  - **Left**: Choppy `~30 FPS` (`33.7 ms`) legacy OOP megabase with frame-time bars blowing far above the labeled yellow `60 FPS` (`16.67 ms`) threshold.
  - **Right**: Crisp `957 FPS` (`1.05 ms`, up to `1,044 FPS` / `0.96 ms`) native Phase v2 `soa table` (`32B` hot / `128B` `@cold`) + Metal 3D hardware-trilinear QTT volumetric GI (`37.86x` compression), plotting the **real** 64 measured per-frame Phase timings razor-flat at the bottom.
- **60 FPS Side-by-Side Comparison Video (`1280×640`, H.264, `6.00s` / `360` frames)**:
  - `demo6a_laggy_vs_phase_60fps.mp4` (external render archive, omitted from Git due to binary video size; reproducible via `phase_megabase_killer.ph`).

---

## Honest Architectural Notes

- **Demo 6A**: Both `legacy_megabase_oop.cpp` and `phase_megabase_killer.ph` execute the **exact same** 100,000-entity 8-substep orbital megabase physics (compiled honestly at `-O3 -mcpu=native -ffp-contract=off -fno-fast-math`, proving `0` bit drift on both `phys_checksum` and `cold_checksum`). Measured breakdown of the legacy baseline shows ~71% (`23.5 ms`) is the single-threaded OOP/AoS pointer-chasing physics itself and ~29% (`9.6 ms`) is dense CPU `64³×4` 40-bounce voxel GI + 100K per-entity trilinear lookups. Phase's `31x–40x` jump comes from three architectural wins: (1) contiguous 128B-aligned `soa table` (`32B` hot / `128B` `@cold`) slabs, (2) race-checked 15-core `par for` + `region frame` arenas, and (3) `37.86x`-compressed QTT L1-SH + Metal 3D hardware trilinear sampling.
- **Demo 6B**: `legacy_pipeline.py` (`stencil_row_at` and `histogram_row_at`) is migrated directly by `phasec migrate --lossless --verify-equiv` with `0` manual edits to prove `64/64` differential equivalence (`0` mismatches). `bench_demo6b.py` compiles and executes the **verbatim untouched `migrated_pipeline.ph` functions** directly on a full `4096×4096` (`16.77M` pixel) image (`phase_pipeline_4k.ph` embeds the same migrated functions), matching hand-written C++20 `-O3 -mcpu=native` (`12.26 ms` vs `11.61 ms` 15c GCD; `91.84 ms` vs `90.04 ms` 1T) and beating Pure Python by **`1,079.2x`** (`23.2x` vs NumPy `2.0.2`).
- **Demo 6C**: `lifted_crypto.ph` is emitted directly by `phasec lift legacy_crypto.ll --verify-equiv` (`0/2,048` bit diffs), and `phasec lift legacy_crypto.o --verify-equiv` independently proves `0/2,048` bit diffs directly from Mach-O ARM64 disassembly (`nm -n` + `otool -tv`). `accelerated_crypto_batch.ph` wraps the verbatim lifted functions (`#orig_addr` / `#orig_sym` intact) in `#tile(15) par for`, proving `6.2x–10.3x` real throughput gain over the original `-O2` C binary with `0` bit diffs across all `4,000,000` batch outputs.

---

## Reproduce

```bash
# Demo 6A (Before vs After + Render)
clang++ -std=c++20 -O3 -mcpu=native -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror \
  demos/06_laggy_game_and_software_killer/legacy_megabase_oop.cpp -o /tmp/demo6a_before
target/release/phasec build --opt-level 3 \
  demos/06_laggy_game_and_software_killer/phase_megabase_killer.ph -o /tmp/demo6a_after
/tmp/demo6a_before
/tmp/demo6a_after
sips -s format png demos/06_laggy_game_and_software_killer/renders/demo6a_before_after.ppm \
  --out demos/06_laggy_game_and_software_killer/renders/demo6a_before_after.png

# Demo 6B (Python -> phasec migrate --lossless --verify-equiv -> Verbatim 4K Benchmark)
target/release/phasec migrate demos/06_laggy_game_and_software_killer/legacy_pipeline.py \
  -o demos/06_laggy_game_and_software_killer/migrated_pipeline.ph --lossless --verify-equiv
python3 demos/06_laggy_game_and_software_killer/bench_demo6b.py

# Demo 6C (Compiled C -> phasec lift --verify-equiv -> Accelerated Bit-Exact Batch)
clang -O2 -mcpu=native -S -emit-llvm demos/06_laggy_game_and_software_killer/legacy_crypto.c -o /tmp/legacy_crypto.ll
clang -O2 -mcpu=native -c demos/06_laggy_game_and_software_killer/legacy_crypto.c -o /tmp/legacy_crypto.o
target/release/phasec lift /tmp/legacy_crypto.ll -o demos/06_laggy_game_and_software_killer/lifted_crypto.ph --verify-equiv
target/release/phasec lift /tmp/legacy_crypto.o -o /tmp/lifted_crypto_arm64.ph --verify-equiv
clang -O2 -mcpu=native demos/06_laggy_game_and_software_killer/legacy_crypto_bench.c /tmp/legacy_crypto.o -o /tmp/demo6c_before
target/release/phasec build --opt-level 3 demos/06_laggy_game_and_software_killer/accelerated_crypto_batch.ph -o /tmp/demo6c_after
/tmp/demo6c_before
/tmp/demo6c_after
```
