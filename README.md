# Project Phase (`phasec` v2.8)

**A memory-safe, data-oriented, agent-first systems, ML, graphics, and quantum programming language — co-designed with its compiler, grammar, and Apple Silicon runtimes for zero-two-language-tax performance.**

Phase compiles pure `.ph` source directly to native LLVM IR and Apple Silicon ARM64/NEON/SME2/Metal code with **zero `extern "C"` boilerplate**, compile-time data-race freedom (`[E_PAR_ALIAS]`), deterministic region arenas (`region r { alloc<T>(n) in r }`), hot/cold `soa table` layouts, native `1.58-bit` BitNet (`tensor<t2>`), tensor-train MPO/QTT compression, differentiable programming (`grad`), quantum circuit regimes (Clifford, Q-LICM Walker-Vose, `#mps(chi)`, ZX + GridSynth), and a machine-verifiable `0/0`-conflict LALR(1) + PURE-GBNF grammar for zero-syntax-error LLM code generation.

---

## Visual Gallery (Demos 01–13)

| Demo 13 (V1): Sunset Dusk Canyon (`631 us` open, `0` drops) | Demo 13 (V2): Live Swap `V1->V2` (`618 us`, `0.0` drift) | Demo 13 (V3): Live Swap `V2->V3` (`780 us`, `220+ km/h`) |
|---|---|---|
| ![Demo 13 V1 Sunset](demos/13_phase_live_3d_hotreload/renders/v1_sunset.png) | ![Demo 13 V2 Aurora Ice](demos/13_phase_live_3d_hotreload/renders/v2_aurora_ice.png) | ![Demo 13 V3 Quantum Warp](demos/13_phase_live_3d_hotreload/renders/v3_quantum_warp.png) |

| Demo 07: `PhaseCraft` 3D Voxel Engine (`446–451 FPS`) | Demo 10: `PhaseDrift 3D ULTRA` 100% Pure `.ph` Metal PBR (`196.2 FPS`) |
|---|---|
| ![PhaseCraft 3D World](demos/07_phasecraft_voxel_rewrite/renders/phasecraft_3d_world.png) | ![PhaseDrift 3D ULTRA Native](demos/10_phasedrift_3d/renders/phasedrift_ultra_native.png) |

| Demo 12: Differentiable Pacejka + Quantum Timeline MCTS | Demo 06A: 100K Megabase OOP (`24–30 FPS`) vs Phase (`957–1,044 FPS`) |
|---|---|
| ![Quantum Drift Timelines](demos/12_phase_diff_quantum_drift/renders/quantum_timelines_hero.png) | ![Demo 6A Before vs After](demos/06_laggy_game_and_software_killer/renders/demo6a_before_after.png) |

| Demo 07: `PhaseCraft` Symmetric Before vs After | Demo 10: `PhaseDrift 3D ULTRA` Three-Biome Triptych |
|---|---|
| ![PhaseCraft Before vs After](demos/07_phasecraft_voxel_rewrite/renders/phasecraft_before_after.png) | ![PhaseDrift ULTRA Triptych](demos/10_phasedrift_3d/renders/phasedrift_ultra_triptych.png) |

| Demo 01: Live `< 1 ms` Hot-Reload Swarm (`924–1,182 FPS`) | Demo 09: AI-Programmed `PhaseDraft` (`8.79M tournaments/s`) |
|---|---|
| ![Demo 01 After Hotswap](demos/01_phase_swarm_engine/renders/after_hotswap.png) | ![Demo 09 Gameplay](demos/09_phasefable_drafting_game/renders/phasedraft_gameplay.png) |

---

## Architecture

Phase is organized as a **12-crate Rust 2024 compiler workspace** paired with hardened native C/Objective-C/Metal runtimes:

```text
phase/
├── grammar/
│   ├── phase.y                # Authoritative Bison LALR(1) grammar (0 S/R, 0 R/R conflicts)
│   └── phase.gbnf             # Algorithmic PURE-GBNF (1,249 rules / 4,616 libllama rules, 100% parity)
├── crates/
│   ├── phase-lexer            # Lexical scanner, ASI rules, Unicode/escape validation
│   ├── phase-ast              # Unified AST & Span model
│   ├── phase-parser           # Parser matching grammar/phase.y 1:1
│   ├── phase-hir              # Linear/affine ownership, region escape, [E_PAR_ALIAS], builtin typing
│   ├── phase-graph            # Canonical Graph IR & binary .phir serialization
│   ├── phase-egraph           # Equality saturation & algebraic rewrites
│   ├── phase-par              # Automatic parallel lowering (#tile, par for, par reduce, Q-LICM)
│   ├── phase-codegen          # LLVM IR emitter, selective Metal linking, ASan/TSan, witness_v6 proofs
│   ├── phase-qasm             # OpenQASM 3.0 / CUDA-Q export, ZX calculus, BigInt GridSynth, PathSum verifier
│   ├── phase-tensor           # Tensor/MPO/QTT shape & contraction analysis
│   ├── phase-agent            # Formatter, JSON check/query, CRC-32C PHPT patch, LinTS autotuner, GBNF, evolve
│   └── phase-cli              # `phasec` CLI (18 subcommands incl. migrate, lift, bindgen, evolve)
├── runtime/                   # Native ARM64 NEON / SME2 / Metal 4 C & ObjC runtimes (ASan+TSan verified)
│   ├── phase_rt.{h,c}         # Region slab arenas, SplitMix64 PRNG, GCD par_for, native file/stdout/CLI I/O
│   ├── phase_bitnet.{h,c,m,metal}   # 1.60 bpw M5-One16, SME2 BMOPA/BMOPS, batched GEMM, FWHT INT8 KV
│   ├── phase_tensor_rt.{h,c}  # Tensor contractions, SME2 MPO, MPS VQE, 6 fused NEON ML ops
│   ├── phase_gfx_metal.{h,m}  # Selective-link Metal compute shader dispatch (StorageModeShared UMA)
│   ├── phase_qtt.{h,c,m,metal}# Octree-QTT volumetric GI compression + Metal 3D hardware trilinear + AD
│   ├── phase_sb.{h,c,m,metal} # Symplectic Bifurcation Ising/QUBO optimizer
│   ├── phase_quantum_rt.{h,c} # Stabilizer tableau, pooled FCMA statevector, hierarchical Walker-Vose
│   └── phase_hotreload.{h,c}  # SHA-256 + CRC-32C ABI-checked < 1 ms .dylib hot-reload
├── benches/                   # 7-Language Rosetta Gauntlet & microbenchmarks
├── demos/                     # Flagship Demos 01–13 (all pure native .ph verified with phasec check/fmt)
├── docs/                      # GRAMMAR.md, GRAPH_IR.md, LINEAR_OWNERSHIP.md
└── schema/                    # graph_ir.schema.json
```

---

## 7-Language Rosetta Benchmark Gauntlet (`83/83 MATCH | 0 Drift`)

One clean, un-stitched serial pass (`3` warmups + `7` timed reps via `/usr/bin/time -l`) on **Apple M5 Pro (`15`-core ARM64, macOS, Apple `clang 21.0.0`, `rustc 1.100.1`, `swiftc 6.4.2`, `Node v26.13.1`, `NumPy 2.0.2`, `Python 3.9.6`)** verifying exact 64-bit FNV-1a checksum parity across all **83/83** variants. Full tables & honest notes: [`benches/multi_lang_gauntlet/README.md`](benches/multi_lang_gauntlet/README.md).

| Workload | Phase (Pure `.ph`, `0 extern "C"`) | C++20 (`-O3`) | Rust (`1.100.1`) | Swift (`6.4.2`) | Node.js (V8) | NumPy (`2.0.2`) | Python (`3.9.6`) | Phase vs Python |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **R1: 100K Swarm** (`10` ticks) | **`2.541 ms`** (`soa table 15c`) | `2.868 ms` GCD *(1.941 pool)* | `3.197 ms` GCD *(3.137 pool)* | `3.970 ms` GCD | `4.747 ms` SoA | `17.072 ms` | `802.789 ms` | **`315.9x`** |
| **R2: 4K Stencil + Hist** (`16.7M` px) | **`2.793 ms`** (`#simd 15c`, 0 intr.) | `4.918 ms` GCD *(1.315 NEON)* | `4.552 ms` GCD *(4.160 pool)* | `4.492 ms` GCD | `152.641 ms` | `187.691 ms` | `13,564.820 ms` | **`4,856.7x`** |
| **R3a: 4096² Dense FP32 GEMV** | **`0.483 ms`** (`138.9 GB/s`, `66.2 MiB`) | `0.384 ms` Accel *(0.343 NEON)* | `0.346 ms` GCD *(0.300 pool)* | `0.391 ms` Accel | `8.963 ms` | `0.396 ms` BLAS | `251.324 ms` | **`520.3x`** |
| **R3b: 4096² Ternary GEMV** | **`0.320 ms`** (`t2` SME2) / **`0.644 ms`** (`7.19 MiB` LUT) | `0.529 ms` LUT *(0.105 SDOT)* | `0.511 ms` LUT *(0.092 SDOT)* | `0.613 ms` LUT | `4.156 ms` | `17.279 ms` | `380.674 ms` | **`1,189.6x`** |
| **R4: 2M ChaCha + CRC32** | **`3.258 ms`** (RE prims, `9.75 MiB`) | `3.765 ms` LUT *(0.683 hwcrc)* | `2.736 ms` LUT *(0.675 hwcrc)* | `3.300 ms` LUT | `29.728 ms` | `83.267 ms` | `5,974.829 ms` | **`1,833.9x`** |

*Highlights*: Safe portable Phase beats portable C++20/Rust/Swift GCD on **R1** (`2.541 ms`) and **R2** (`2.793 ms`, `1.6x–1.8x` faster than portable C++/Rust/Swift), posts the **lowest Peak RSS of all 7 languages** on R3a (`65.91–66.19 MiB`) and R4 (`9.52–9.75 MiB`), posts the lowest Peak RSS among all 7 T-MAC LUT implementations on R3b (`6.95–7.19 MiB`; Rust SDOT uses `6.38 MiB` without a LUT), and hits `0.320 ms` (`1.65x–1.92x` faster than C++/Rust/Swift T-MAC LUT) using native `1.60 bpw` `tensor<t2>` SME2. Where hand-written C++/Rust intrinsics lead (NEON R2, SDOT R3b, hardware `__crc32w` R4), those numbers are shown transparently side by side.

---

## Flagship Demos (`01`–`13`)

Every flagship Phase demo below is **100% pure native `.ph` (`ZERO extern "C"`)** — all runnable demo `.ph` sources pass `phasec check`, PURE-GBNF validation, and (except Demo 05's intentionally broken `draft.ph` repair input and Demo 06's verbatim `migrate`/`lift` outputs) `phasec fmt --check` (Demos 10 & 12 also ship optional standalone Objective-C/Metal PBR viewers in `metal/`):

| # | Demo | What It Proves | Key Measured Result (Apple M5 Pro) |
|---|---|---|---|
| **01** | [`01_phase_swarm_engine`](demos/01_phase_swarm_engine/README.md) | 65,536-entity `soa table` swarm + `37.86x` Octree-QTT Metal 3D GI + Symplectic Bifurcation AI + `< 1 ms` ABI-checked `.dylib` live hot-reload | **`1.082 ms` p50 (`924 FPS`)** (up to `1,182 FPS`), **`0.578 ms`** live plugin swap with `0.0` state drift, bad ABI rejected (`-11`) |
| **02** | [`02_phase_bitnet_llm`](demos/02_phase_bitnet_llm/README.md) | Native `1.60 bpw` `tensor<t2>` (`M5-One16`) & `1.00 bpw` `tensor<b1>` BitNet LLM engine + Split-K FlashDecoding + Wave 5 FWHT INT8 KV | **BitNet-2B-4T (`seq=512`)**: **`216.7 tok/s` wall (`234.8 tok/s` GPU)**, `497.6 MB` (**`9.32x` vs FP16**); **BitNet-7B**: **`116.4 tok/s`**, **`9.54x` vs FP16**; **`64/64`** matched-KV parity vs FP64 CPU |
| **03** | [`03_phase_quantum_studio`](demos/03_phase_quantum_studio/README.md) | 1,057Q (`d=23`) surface code QEC + 12Q/20Q VQE with automatic Q-LICM Walker-Vose + `26Q` `#mps(16)` + untruncated `QFT-16` ZX & GridSynth | **`1.270 ms/cycle`** 1,057Q QEC; **`8,866x` median (`9,584x` peak)** 20Q shot speedup (`4.69x` vs manually hoisted C++20 GCD); `QFT-16`: `624 -> 414` gates, **`T = 6,757`**, PathSum verified |
| **04** | [`04_phase_ml_trainer`](demos/04_phase_ml_trainer/README.md) | Compiler-native `grad()` reverse-mode AD + low-rank `D=4096` `MpoSwiGLU` (`chi=8`) + differentiable `qtt_ad_step` inverse volumetric lighting | `grad()` FD `6.67e-12` (`404,690x` MSE drop); low-rank `MpoSwiGLU` **`7.69 ms`/step & `83.2 MB`** vs full-rank dense C++/Accelerate `86.28 ms` & `1,227 MB` (explicit algorithmic tradeoff); `128³` QTT AD **`275.8x`** compression |
| **05** | [`05_phase_agent_autopilot`](demos/05_phase_agent_autopilot/README.md) | Zero-human-edits autonomous repair (`PHPT` CRC-32C binary patch) + `proof_witness_v6` + Contextual LinTS `phasec autotune` (`960/960` configs) | Cold `witness_v6` **`15.1 us`** (`258 us` on 7,023-node stress); strict-IEEE **`2.28x`** (`230.3 -> 101.0 ms`, `2.96x` vs C++20 1T); opt-in `#fast_math` **`2.33x`** (`98.7 ms`) |
| **06** | [`06_laggy_game_and_software_killer`](demos/06_laggy_game_and_software_killer/README.md) | End-to-end "laggy killer": 6A 100K Megabase + Voxel GI; 6B `phasec migrate` Python 4K pipeline; 6C `phasec lift` compiled C `.ll` & ARM64 `.o` | **6A**: `24–30 FPS` OOP C++ -> **`957–1,044 FPS` (`31x–40x`)**, `0` drift; **6B**: **`1,079x`** vs Python (`12.26 ms`), `64/64` vectors; **6C**: `2,048/2,048` `0` bit diffs -> **`6.2x–10.3x`** parallel batch |
| **07** | [`07_phasecraft_voxel_rewrite`](demos/07_phasecraft_voxel_rewrite/README.md) | 100% symmetric 32×32-chunk (`16.78M`-voxel) voxel engine: 3D BFS light, `475,907` packed 64-bit quads, 161 TNT blasts, 32K mobs, `0` per-frame allocs | **`46.1–51.4 ms` init (`8.3x–9.2x`)**, **`2.22–2.24 ms` mean (`446–451 FPS`, `5.2x–5.3x` vs C++20 OOP `85.2 FPS`)**, **TNT P95 `6.85–7.69 ms` (`130–146 FPS`)**, **5/5 bit-exact parity** |
| **08** | [`08_phasefable_5_2`](demos/08_phasefable_5_2/README.md) | `PhaseFable-5.2`: DEQ-Loop + Wake-Sleep Associative Memory + `1.58-bit` Ternary MPO + GRPO RL + RoPE/Anderson DEQ (0 Python/PyTorch) | Global FD **`5.239e-10`**; v4 unseen test acc **`73.0%`** at `T=4` (**`14.6x`** vs `5.0%` Dense TF) at **`3,692 tok/s`** (`6,154 tok/s` at `T=2`), `23.63 KB` (`24,196 B`) `.phbin`, `51.4 MiB` RSS |
| **09** | [`09_phasefable_drafting_game`](demos/09_phasefable_drafting_game/README.md) | AI-programmed pure-Phase drafting games synthesized, formatted, compiled, and executed across 10,000 tournaments | `85.0%` compile & balanced synergy lift (`16.88 KB` `.phbin`); generated game runs 10K tournaments in **`1.138 ms` (`8.79M /s`)** — **`120.7x`** vs Node.js, **`613.5x`** vs Python |
| **10** | [`10_phasedrift_3d`](demos/10_phasedrift_3d/DEMO10_REPORT.md) | `PhaseDrift 3D ULTRA`: Tri-Teacher 3D AST coder + **100% pure native `.ph` Metal PBR (`phasedrift_ultra_native.ph`, ZERO `extern "C"`, ZERO `.m` harness)** | `100%` unseen 20-prompt AST fidelity (`3,680 tok/s`); 10K-step physics **`0.165 ms`** (`1.94x` C++, `78.8x` Python); **pure `.ph` Metal PBR `196.2 FPS` (`5.10 ms/frame`, `1280×720`, live 4-car Pacejka, `0` leaks)** |
| **11** | [`11_phasefable_next`](demos/11_phasefable_next/PHASEFABLE_NEXT_REPORT.md) | `PhaseFable-Next v3` (`S=64` multi-line codegen) + **v3.5 Batched Self-Speculative Decoding (`phasefable_next_v3_5_speculative.ph`)** + V2.7 SME2 VG4 proof | **`100.0%` (`50/50`)** raw `pass@1` @ `3,523.9 tok/s`; **v3.5 true Layer-0 `T=1->T=8` spec `1.91x` (`15,268 tok/s` @ `D=256`) & `2.04x` (peak `2.29x`, `6,487 tok/s` @ `D=512`), `0` drift**; VG4 `bitnet_gemm_t2_cpu` **`1.86x–3.01x` (up to `3.79M tok/s`)** |
| **12** | [`12_phase_diff_quantum_drift`](demos/12_phase_diff_quantum_drift/DEMO11B_REPORT.md) | Manual reverse-mode backprop (`backward_pacejka_200`) through 200-step 3D Pacejka physics + `O(1)` contiguous `region` snapshot-ring Quantum Timeline MCTS + standalone ObjC Metal PBR viewer | Central FD **`1.086e-07`**; 80 AdamW steps in **`0.906 ms`** (`-17.3%` loss); **16 timelines (`640` states) in `23.0 us`** (`0` per-step allocs, `1.91 MiB` RSS; Rank 4 `63.48`); standalone ObjC Metal viewer **`54.5 FPS`** |
| **13** | [`13_phase_live_3d_hotreload`](demos/13_phase_live_3d_hotreload/DEMO13_REPORT.md) | **100% pure `.ph` Metal PBR 3D Drift Engine with live `< 1 ms` `.dylib` mid-drive hot-reload** (`world_v1_sunset` -> `world_v2_aurora_ice` -> `world_v3_quantum_warp`, 600-frame 10s @ 60 FPS) | **`726 us` (`V1->V2`) / `690 us` (`V2->V3`)** median swaps (`618–780 us`), **`0.0` kinematic drift**, **`145.71 FPS` (`0/600` dropped frames)** @ `1280×720`, **`19.55 MiB` RSS**, raw `write_stdout_bytes` -> 10s 60 FPS MP4 in `5.89s` (`102 FPS`), Release + ASan+UBSan + TSan CLEAN |

### Sprint V2.7 SME2 VG4 Batched Self-Speculative Decoding & Native Metal PBR (`ZERO extern "C"`)

Measured live on Apple M5 Pro (`--opt-level 3`, 3-run medians, `ZERO extern "C"`), pairing SME2 4-vector vertical ZA extraction (`svread_ver_za32_s32_vg4`), zero-`vaddv` NEON `vpaddq_u8` bitplane quantization, and 8-wide branchless NEON `tensor_silu_mul_f32`:

| Workload (Pure Native `.ph`) | Sequential `<NEON> (T=8)` / `bitnet_gemv_t2_cpu` | Batched `bitnet_gemm_t2_cpu` | Speedup | Max Diff / Drift | Batched Throughput |
|---|---:|---:|---:|---:|---:|
| **`PhaseFable-Next v3.5` `D=256, FFN=2048, 8L`** (`K=4` / `K=8`) | `23.98 ms` (`8,007 tok/s`) | **`12.58 ms` / `13.09 ms`** | **`1.91x` / `1.86x`** | **`0` drift / `0.0`** (`3` rejects) | **`15,268 / 14,670 tok/s`** |
| **`PhaseFable-Next v3.5` `D=512, FFN=4096, 8L`** (`K=4` / `K=8`) | `41.39 ms` (`3,093 tok/s`) | **`20.66 ms` / `19.73 ms`** | **`1.93x` / `2.04x`** *(peak `2.29x`)* | **`0` drift / `0.0`** (`1` reject) | **`6,196 / 6,487 tok/s`** |
| **`v26b` Kernel `256×256`, `K=4` / `B=16`** | `2.95 us` / `11.36 us` | **`1.19 us` / `4.23 us`** | **`2.48x` / `2.69x`** | **`0.0` diff** | **`3.36M / 3.79M tok/s`** |
| **`v26b` Kernel `1024×1024`, `K=4` / `B=16`** | `14.47 us` / `68.23 us` | **`5.20 us` / `23.28 us`** | **`2.78x` / `2.93x`** | **`0.0` diff** | **`769.2K / 687.2K tok/s`** |

Also verified pure `.ph` (`ZERO extern "C"`): `mpo_export_f32`/`mpo_import_f32` (`0.0` param & forward diff), all 6 fused NEON ops (`< 1e-5` vs scalar refs, full IEEE-754 normal+subnormal `silu_mul_f32`, `kl_div` FD `1.093e-06`), and **`PhaseDrift 3D ULTRA Native` (`demos/10_phasedrift_3d/phasedrift_ultra_native.ph`, ZERO `.m` harness)** running live 4-car Pacejka AI tandem + Quantum Ghost Twin + `1280×720` smooth-CSG Metal PBR via `gpu_shader_load`/`gpu_dispatch_rgb`/`write_bytes` at **`196.2 FPS` (`5.10 ms/frame`, `22.95 MiB` Peak RSS)** with **`bitnet_live_allocs() == 0 && mpo_live_allocs() == 0 && gpu_gfx_live_allocs() == 0`** under Release, ASan+UBSan (`ASAN_OPTIONS=symbolize=0:detect_leaks=0`: `0` ASan/UBSan errors; LSan disabled via `detect_leaks=0`), and TSan (`0` races).

---

## Quickstart CLI (`phasec`)

```bash
# Build the compiler (Rust 2024, zero warnings)
RUSTFLAGS="-D warnings" cargo build --release -p phase-cli

# Typecheck, format-check, and verify contracts/bounds proofs (JSON for AI agents)
target/release/phasec check demos/11_phasefable_next/v26b_speculative_gemm_bench.ph --format json
target/release/phasec fmt --check demos/11_phasefable_next/v26b_speculative_gemm_bench.ph
target/release/phasec verify demos/01_phase_swarm_engine/main.ph --format json

# Build & run native Release (-O3) or ASan+UBSan sanitized binaries
target/release/phasec build --opt-level 3 demos/11_phasefable_next/v26b_speculative_gemm_bench.ph -o /tmp/v26b_bench
/tmp/v26b_bench

target/release/phasec build --sanitize demos/11_phasefable_next/v26b_speculative_gemm_bench.ph -o /tmp/v26b_bench_asan
ASAN_OPTIONS=symbolize=0:detect_leaks=0 /tmp/v26b_bench_asan

# Migrate Python/C/C++/Rust or lift compiled LLVM IR / Mach-O ARM64 .o with equivalence fuzzing
target/release/phasec migrate demos/06_laggy_game_and_software_killer/legacy_pipeline.py \
  -o /tmp/migrated.ph --lossless --verify-equiv
clang -O2 -c demos/06_laggy_game_and_software_killer/legacy_crypto.c -o /tmp/legacy_crypto.o
target/release/phasec lift /tmp/legacy_crypto.o -o /tmp/lifted.ph --verify-equiv

# Emit OpenQASM 3.0 / Clifford+T with ZX + GridSynth + PathSum equivalence proof
target/release/phasec qasm demos/03_phase_quantum_studio/03_qft16_zx_gridsynth.ph \
  --emit qasm --opt --clifford-t --synth-eps 1e-5 --verify-equiv --validate --resources

# Emit machine-readable agent spec & PURE-GBNF grammar for llama.cpp constrained decoding
target/release/phasec agent-spec --format json --gbnf /tmp/phase.gbnf
```

---

## Verification Receipts (Sprint V2.8)

- **Bison LALR(1) Grammar (`grammar/phase.y`)**: **`0` shift/reduce, `0` reduce/reduce conflicts**.
- **PURE-GBNF Constrained Decoding (`grammar/phase.gbnf`)**: `1,249` live rules / `4,616` `libllama.1.dylib` rules, `0` LR cycles, `0` undefined refs, **`473/473` (`100.0%`, `0` divergences)** live `libllama.1.dylib` parity, byte-for-byte parity-locked with `phase-agent` generator (`spec_version = "2.7"`, exact `21/21` `agent_spec == validate_attr` attribute set equality).
- **Workspace Build & Test Suite (`12` crates)**: `RUSTFLAGS="-D warnings" cargo test --workspace -- --test-threads=1` -> **`314/314` (`100%`) Rust tests PASS across `59` test runners (`0` warnings, `0` failed, `0` ignored, `0` filtered out; external macOS `/usr/bin/leaks` subprocess opt-in via `PHASE_RUN_MACOS_LEAKS=1`)**.
- **Sprint V2.8 Compiler & E-Graph Superoptimization Leap**:
  - **Contextually-Typed `i64` Literal Soundness (`phase-hir`)**: Rejects unsuffixed integer literals `> i64::MAX` (and `< i64::MIN` / negated `u64`) cleanly with `[E_INT_LITERAL_OVERFLOW]` across ALL contextual and default-`i64` positions (`let`, `const`, `fn` returns, call args, assignments, compound binary/comparison/shift ops, ranges, `as i64`/`as f64` casts, expression statements, `match` scrutinees/patterns, `assert`/`while`/`if`, aliases, structs/enums), while propagating contextual integer types (`u64`/`usize`) cleanly to compound expressions (`18446744073709551615 / 3`, `18446744073709551615 >> 1`, `9223372036854775808 as u64`, `-1 as u64`).
  - **E-Graph Superoptimizer (`phase-egraph`, `phase-codegen`)**: Expanded verified algebraic identities, width-aware wrapping constant folding, Hacker's Delight bit-twiddling & unsigned bit-rotates (`@llvm.fshl`/`@llvm.fshr`), unsigned power-of-2 modulo masking, strict IEEE-754 exact normal power-of-2 reciprocal division (`0-bit diff`), `#fast_math` FMA/FMS/FNMA/reciprocal-FMA (`FmaConst`) fusion with safe `reassoc contract` IR flags, SSA-versioned `pure_env` across control-flow mutations, and full runtime-trap preservation (including dynamic/out-of-range shifts and narrow wrapping zero/`-1` divisors) — delivering **`1.97x–2.05x` pure E-Graph-only wall-clock speedup** on top of identical `clang -O3 -mcpu=native` (`259.12 -> 128.23 ms`, **`4.03x` vs `-O0`**, `rel_err = 0.00e0`) plus `0-bit diff` across integer & strict-FP suites (`O0`, `O3`, ASan+UBSan).
- **Demo 13 Live `< 1 ms` `.dylib` Hot-Reload 3D Drift Engine (`demos/13_phase_live_3d_hotreload/`)**: Pure-`.ph` Metal PBR host + 3 hot-swappable `.ph` worlds (`V1 Sunset Canyon -> V2 Aurora Ice Sheet -> V3 Quantum Warp Tunnel`) delivering **`726 us` / `690 us`** 3-run median live swaps (`618–780 us`), **`0.0` kinematic drift**, **`145.71 FPS` (`0/600` dropped frames)** @ `1280×720`, **`19.55 MiB` Peak RSS**, `phasec emit-ir --dylib`, direct `write_stdout_bytes` -> 10s 60 FPS MP4 stream in `5.89s` (`101.96 FPS`, verified playable via Apple `AVFoundation` with frames `199/200` and `399/400` decoded and visually verified continuous), adversarial ABI-mismatch rejection, and clean **Release + ASan+UBSan (`ASAN_OPTIONS=symbolize=0:detect_leaks=0`) + TSan (`TSAN_OPTIONS=symbolize=0:halt_on_error=1`)** runs with `hot_reload_live_allocs == 0 && hot_reload_live_bytes == 0 && gpu_gfx_live_allocs == 0`.
- **Sanitizers & Runtime Hardening**: `test_phase_bitnet.c` & `test_phase_tensor_rt.c` + Demos `01`–`13` verified under Release, ASan+UBSan (`detect_leaks=0`: `0` ASan/UBSan errors; LSan disabled via `detect_leaks=0`), and TSan (`halt_on_error=1`: `0` data races) with deterministic `live_allocs == 0 && live_bytes == 0`.
- **Public-Repo Hygiene**: `0` local/host paths, `0` secrets/PII, `0` files `> 5 MB` (largest tracked file `1.18 MiB`), dual-licensed under `LICENSE-MIT` / `LICENSE-APACHE`.
- **Full Development & Audit History**: See [`PHASE_LOG.md`](PHASE_LOG.md).

## License

Dual-licensed under [MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE) (`Cargo.toml`).
