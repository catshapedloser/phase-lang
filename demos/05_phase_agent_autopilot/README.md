# Phase v2 Flagship Demo 5 — Autonomous Self-Evolving Phase Agent Autopilot

A zero-human-edits autonomous compiler-agent loop implemented in Rust (`crates/phase-agent/examples/demo5_autopilot.rs`) driving the real compiled `target/release/phasec` CLI on a Phase v2 **`soa table ParticleSwarm` + 8-substep symplectic physics + 2-layer fused MLP scoring** workload (`N = 131,072` particles, 192 frames).

## Autonomous 7-Step Pipeline (Zero Human Edits)

1. **`phasec query draft.ph --format json`**: Inspects all unified preorder AST/HIR `NodeId`s, discovering `soa table ParticleSwarm`, `step_swarm_physics_ml`, and `main`.
2. **`phasec check draft.ph --format json`**: Catches the deliberate draft bug (`E_NO_ACTIVE_REGION`: allocating `ParticleSwarm::new(n) in sim` outside `region sim`) with structured JSON `suggested_fix`.
3. **Diagnostic-Driven Repair -> CRC-32C Binary `PHPT` (`phasec patch`)**:
   - Programmatically synthesizes a brace-balanced repair patch wrapping `main` in `region sim { ... }`,
   - Emits a CRC-32C binary `PHPT` (`repair.phpt`) via `phasec patch --emit-phpt`,
   - Proves **1-bit flipped corrupted `PHPT` is deterministically rejected** by CRC-32C,
   - Applies authentic `repair.phpt` directly to `draft.ph` -> `repaired.ph`.
4. **`phasec fmt --check` & `phasec check --format json`**: Confirms canonical idempotent formatting and `0` diagnostics (`ok: true`).
5. **`phasec verify --format json` + Real `repaired.ph` HIR `proof_witness_v6` + 7,023-Node Stress**:
   - Proves **`0` unproven contracts**, `3` discharged `requires` contracts, `25` statically elided bounds checks, and a 64-hex SHA-256 witness.
   - Lowers **`repaired.ph`'s actual typed HIR** into `witness_v6::ColdExprArena` + `ProofArena` (`191` expr nodes / `284` proof nodes), verifies cold deserialization in **`15.1 us`** with ARM64 HW SHA-256 (`hw_sha256 = true`).
   - Also runs the 7,023-node synthetic cold `proof_witness_v6` stress benchmark (`cold_min = 258.0 us`, `cold_p50 = 261.9 us`).
6. **Matched `-O3` vs `-O3` Contextual LinTS `phasec autotune` (`960/960` Unique Features & Attrs)**:
   - Verifies **`has_soa = true`** from static IR profiling (`ItemBody::SoaTable`) and **`960/960` unique Contextual LinTS feature vectors AND `960/960` unique emitted Phase attribute combinations** (`8 backends x 5 tiles x 3 unrolls x 4 fuses x 2 assume`; `#fast_math` is never implicitly bundled with `soa_fuse` and is only evaluated explicitly via opt-in `--allow-fast-math`).
   - Runs `phasec autotune` (matched `-O3` baseline vs `-O3` candidates + transactional 23-byte CRC-32C `PHPT` rollback + NaN-safe output oracle) -> emits `best.ph` (`#simd`, `#schedule("cpu_gcd")`, `#unroll(4)`, `#fuse(3)`, `#assume_contracts`, `#fast_math`, `tile = 1`) and `autotune_report.json`.
   - Autotuner matched `-O3` vs `-O3` timings: strict-IEEE baseline `221.66 ms` -> **`#simd + #unroll(4)` (`CPU-GCD(t=1,u=4,f=3,asm=1)`) `98.17 ms` (`2.26x`)**; opt-in `#fast_math` baseline `225.03 ms` -> **`95.81 ms` (`2.35x`, `8.38B -> 2.59B` instructions retired)**.
7. **Head-to-Head Benchmarks & Full Sanitizer Verification (Apple M5 Pro)**:
   - Phase `repaired.ph` (`-O3`, unscheduled baseline, full process): `230.29 ms` (`chk = 8706618.8561`)
   - **Phase strict-IEEE (`#simd + #unroll(4)`, `--no-fast-math`, full process)**: **`100.97 ms`** (**`2.28x` vs `-O3` baseline**, exact IEEE checksum `8706618.8561`, **`2.96x` faster than C++20 1T**)
   - **Phase autotuned `best.ph` (opt-in `#fast_math`, full process)**: **`98.70 ms`** (**`2.33x` vs `-O3` baseline**, `chk = 8706618.8474`, `rel_err = 3.96e-10` vs C++20)
   - Fair standard C++20 `-O3 -mcpu=native` 1T (`baseline_cpp20.cpp`): `298.55 ms` (`chk = 8706618.8508`)
   - Fair hand-fused in-process multi-core GCD C++20 `-O3 -mcpu=native` (1 fused GCD barrier/frame vs Phase's 2 separate `par for` + `par reduce` barriers/frame + process spawn): `58.84 ms` (reported transparently; Phase's strict-IEEE `#simd+#unroll(4)` is `1.72x` slower than hand-fused in-process C++20 MT GCD and `2.96x` faster than C++20 1T).
   - **`phasec build --sanitize` (ASan + UBSan)**: CLEAN (`0` errors).
   - **ThreadSanitizer (`-fsanitize=thread -O3`, `TSAN_OPTIONS=symbolize=0:halt_on_error=1`)**: CLEAN (`0` data races).

## Reproduce

```bash
cargo build --release -p phase-cli
cargo run --release -p phase-agent --example demo5_autopilot
```
