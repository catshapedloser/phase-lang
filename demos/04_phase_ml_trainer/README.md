# Phase v2 Flagship Demo 4 — Zero-Two-Language-Tax Native ML Training Engine

A complete, self-contained **native differentiable programming & ML training engine** written in **100% pure native Phase** (`ZERO extern "C"`, zero Python, zero C++ glue), compiled natively by `phasec` on Apple M5 Pro.

## Capabilities Demonstrated

1. **Part 1 — Compiler-Native `grad()` Reverse-Mode AD (`tensor<f64>[8, 8]` SwiGLU Head)**:
   - Differentiates directly through Phase matrix multiplication (`x @ w`), `exp()`, SiLU nonlinearity, and MSE loss via `grad(|p| swiglu_head_loss(p, rx, rt), &w_t)`.
   - Exact central finite-difference gradient check across all 64 weights: **`fd_max_err = 6.67e-12`**.
   - 120 decoupled AdamW (`wd = 1e-4`) steps inside `region part1`: **`404,690.2x` MSE drop** (`0.04099 -> 1.013e-7`).
2. **Part 2 — Low-Rank Structured 2-Layer Residual `MpoSwiGLU` (`D = 4096 = 8x8x8x8`, `chi = 8`, `B = 16`) vs Full-Rank C++20/Accelerate Dense Reference**:
   - **Algorithmic Framing (Important)**: This compares a **low-rank tensor-train MPO factorization (`chi = 8`, `55,296` trainable parameters)** against a **full-rank dense MLP (`100,663,296` parameters)** on structured multi-frequency features (where low-rank MPO representation has strong inductive bias). These are **different algorithmic model classes**, not equivalent full-rank GEMMs: full-rank dense achieves `2.94x` lower final training MSE (`0.000152` vs `0.000447`), while low-rank MPO trades full-rank expressivity for `1,820.4x` parameter reduction, `14.7x` lower peak RAM, and `11.2x` faster step time.
   - 6 Zero-Pack RTL GCD SME2 MPO projections (`Wg1, Wu1, Wd1, Wg2, Wu2, Wd2`) + `par for` clamped-SiLU/SwiGLU (exact clamped derivative `+sig(±15)` for `|g| > 15`) + O(1) `region step_mem` activation/gradient arena + decoupled AdamW + NaN-safe checks + deterministic handle cleanup on every exit path.
   - Analytical vs central finite-difference gradient check (`mpo_verify_fd` with scale-invariant `fmax(fmax(|fd|, |ad|), 1e-7)` denominator): **`2.96e-4` max relative error**.
   - Fair `/usr/bin/time -l` measurement on Apple M5 Pro (`D = 4096, B = 16`, 80 AdamW steps; dense baseline uses shared single `dW` scratch buffer and GCD-parallel SwiGLU loops):

| Metric | Fair Full-Rank C++20 + Accelerate Dense (`bench_dense_baseline.cpp`) | Low-Rank Phase Native 2-Layer `MpoSwiGLU` (`mpo_swiglu_train.ph`) | Algorithmic Tradeoff |
|---|---:|---:|---:|
| Model Class / Params | Full-rank dense (`100,663,296`) | **Low-rank MPO `chi=8` (`55,296`)** | **`1,820.4x` fewer params** |
| Real MSE Loss Drop (80 steps, structured batch) | **`0.1458 -> 0.000152` (`958.7x`)** | `0.1479 -> 0.000447` (`330.7x`) | Dense reaches `2.94x` lower MSE; both `> 200x` |
| **Steady-State Step Time (p50)** | `86.28 ms` | **`7.69 ms`** | **`11.22x` faster** (low-rank ops) |
| **Steady-State Step Time (p95)** | `104.89 ms` | **`9.00 ms`** | **`11.65x` faster** |
| **Total 80-Step Wall Time** | `7.12 s` | **`0.61 s`** | **`11.67x` faster** |
| **Peak Memory Footprint (`time -l`)** | `1,226.86 MB` (`1.20 GiB`, shared `dW`) | **`83.23 MB`** | **`14.74x` less peak RAM** |
| **Max Resident Set Size (RSS)** | `1,230.06 MB` | **`83.81 MB`** | **`14.68x` less max RSS** |

3. **Part 3 — Native `qtt_ad_step` Differentiable Inverse Volumetric Lighting (`64^3 x 4` L1-SH & `128^3` Scalar)**:
   - Optimizes 3D volumetric radiance & density fields **directly in compressed QTT tensor-train core space** without materializing a dense `128^3` volume!
   - **`64^3 x 4` L1-SH**: **`57.31x` compression**, `qtt_ad_verify_fd = 3.55e-9`, **`17,846.4x` MSE drop** in 80 steps.
   - **`128^3` Scalar**: **`275.80x` compression**, `qtt_ad_verify_fd = 5.02e-8`, **`17,989.3x` MSE drop** in 80 steps.

*Verification receipts: `phasec check` PASS, `phasec fmt --check` PASS, `phasec verify` VERIFIED (`9` discharged contracts, `0` unproven contracts, `25` elided bounds checks, `45` proven no-overflow ops), `phasec build --sanitize` (ASan + UBSan) CLEAN (`0` errors), ThreadSanitizer (`-fsanitize=thread`) CLEAN (`0` data races), deterministic allocation balance `mpo_live_allocs = 0, qtt_live_allocs = 0`.*

## Reproduce

```bash
target/release/phasec check demos/04_phase_ml_trainer/main.ph
target/release/phasec fmt --check demos/04_phase_ml_trainer/main.ph
target/release/phasec verify demos/04_phase_ml_trainer/main.ph
target/release/phasec build --opt-level 3 demos/04_phase_ml_trainer/main.ph -o /tmp/demo4_phase_ml_trainer
/tmp/demo4_phase_ml_trainer

# Apples-to-apples D=4096, B=16 Peak RAM & Step-Time comparison vs Fair C++20/Accelerate Dense:
target/release/phasec build --opt-level 3 demos/04_phase_ml_trainer/mpo_swiglu_train.ph -o /tmp/demo4_mpo_swiglu_train
clang++ -std=c++20 -O3 -mcpu=native -framework Accelerate demos/04_phase_ml_trainer/bench_dense_baseline.cpp -o /tmp/demo4_dense_baseline
/usr/bin/time -l /tmp/demo4_mpo_swiglu_train
/usr/bin/time -l /tmp/demo4_dense_baseline
```
