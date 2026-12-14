# PhaseFable-5.2 v2 Technical & Empirical Report

**Date**: 2026-12-13  
**Hardware**: Apple M5 Pro (macOS, `-mcpu=native`)  
**Toolchain**: `phasec 0.1.0` (`target/release/phasec`)  
**Language Purity**: 100% Pure Native Phase (`.ph`), **0 `extern "C"`**, **0 Python/PyTorch runtime**.

---

## 1. Central Finite-Difference Gradient Verification (`phasefable_fd_check.ph`)
Verified analytic backprop against Central Finite Differences `(L(w+eps) - L(w-eps)) / (2*eps)` with `eps = 1e-6` across every v2 parameter group:

| Parameter Group | `max_rel_err` (Analytic vs Central FD) | Status |
|---|---:|---|
| DEQ Input Injection (`w_inj`) | `2.54e-10` | PASS (`< 1e-5`) |
| Contractive Damping (`gamma_t`) | `2.01e-10` | PASS (`< 1e-5`) |
| Fixed-Point Norm (`g_fp`) | `3.69e-10` | PASS (`< 1e-5`) |
| Associative Memory Keys (`mem_k`) | `3.47e-10` | PASS (`< 1e-5`) |
| Associative Memory Values (`mem_v`) | `5.24e-10` | PASS (`< 1e-5`) |
| Token Embedding (`emb`) | `2.95e-10` | PASS (`< 1e-5`) |
| 4-Core MPO (`mpo_c1`) | `2.77e-10` | PASS (`< 1e-5`) |
| Native SME2 MPO (`mpo_verify_fd`, `f32`) | `3.00e-05` | PASS (`< 1e-3`, `mpo_live_allocs = 0`) |
| **v2 Global Max Relative Error (`f64`)** | **`5.239e-10`** | **PASS** |

---

## 2. Scaled Matched-Compute Ablation (`Train=320 / Val=64 / Unseen Test=100`, `S=32`, `D=64`, `V=56`)
All arms trained from random initialization in pure native Phase across 4 reasoning domains (`ALG` 4-hop modular recurrence, `LOG` 4-op register machine, `TOOL` structured tool binding, `CODE` Phase syntax/type repair):

| Arm | Architecture | Packed Size | Step Time (`ms/step`) | Val PPL | Unseen Test Acc (%) | Live CPU `tok/s` |
|---|---|---:|---:|---:|---:|---:|
| **Arm A** | Baseline-TF (2L Dense, `FP32`, `1280` steps) | `226,304 B` (`221.0 KB`) | `1.46 ms` | `2.070` | `5.0%` | — |
| **Arm B** | + DEQ-Loop Contractive Fixed-Point (`T=4`, `640` steps) | — | `6.49 ms` | **`1.621`** | `34.0%` (**6.8x**) | — |
| **Arm C** | + MPO + `1.58b` Ternary + Recurrent + AssocMem + Multi-Depth SFT (`1280` steps) | `17,284 B` (`16.88 KB`) | `21.70 ms` | `1.727` | `35.0%` (**7.0x**) | — |
| **Arm D (`T=2`)** | + GRPO RL (`120` steps, `G=4`) + Effort `low` (`T=2, N=1`) | `17,284 B` | — | — | `26.0%` | `444.5 tok/s` |
| **Arm D (`T=4`)** | + GRPO RL + Closed-Loop Self-Correction (`T=4, N=3`) | `17,284 B` | — | — | `43.0%` | `70.0 tok/s` |
| **Arm D (`T=8`)** | + GRPO RL + Closed-Loop Self-Correction (`T=8, N=5`) | `17,284 B` | — | — | **`45.0%`** (**9.0x**) | `21.9 tok/s` |
| **Arm D (`T=16`)** | + GRPO RL + Closed-Loop Self-Correction (`T=16, N=7`) | `17,284 B` | — | — | `31.0%` | `6.09 tok/s` |

### Key Empirical Findings (v1 -> v2)
- **Eliminated `T=8 / T=16` Collapse**: In v1, `T=8` and `T=16` collapsed to `0.0%`. In v2, DEQ-Loop input injection + contractive RMSNorm + fixed-point penalty + multi-depth curriculum boosted `T=8` to **`45.0%`** (our peak score, **9.0x** over the `1280`-step `226 KB` Transformer baseline) and `T=16` to **`31.0%`**, at **13.1x smaller footprint** (`17,284 B` vs `226,304 B`).
- **Honest Remaining Gap**: Accuracy peaks at `T=8` (`45.0%`) and dips to `31.0%` at `T=16` (and did not yet reach `80%` on the harder 4-hop `S=32` benchmark at `D=64` within `1280` single-example SGD/AdamW steps). Scaling hidden dim to `D=128` with mini-batching (`B=16`) is the next lever.
- **`.phbin` v2 Serialization**: `17,284` bytes (`PHB5` magic + 2-bit/trit ternary attention, DEQ injection, recurrent, AssocMem, and MoE weights + FP32 row scales), `crc32 = 1672876995`, round-trip `max_diff = 9.92e-09`.

---

## 3. Live Unseen Held-Out `<think>...</think><answer>...</answer>` Transcripts (`phasefable_infer`)
Sampled directly from `phasefable_infer` (`S=32`, zero-leakage unseen test seeds `36..39`):
- **`ALG`**: `<BOS> <ALG> 30 6 27 7 28 6 29 4 <think> 8 ; 2 ; 0 ; 6 | 7 6 </think> <answer> 30 = 0 6 </answer> <EOS>`
- **`LOG`**: `<BOS> <LOG> 1 0 0 33 34 35 35 | <think> 1 0 0 0 0 1 0 0 0 0 </think> <answer> 32 0 0 1 </answer> <EOS>`
- **`TOOL`**: `<BOS> <TOOL> 33 3 , 7 = 38 | | <think> 33 = 3 , 7 = 7 ; 33 7 </think> <answer> 38 33 3 7 </answer> <EOS>`
- **`CODE`**: `<BOS> <CODE> 39 41 = 1 ; 44 | 41 <think> 41 | 46 = 1 ; 46 39 = 1 </think> <answer> 46 39 = 1 </answer> <EOS>`

---

## 4. Verification, Sanitizers & Visual Assets
- **`phasec check` & `phasec fmt --check`**: Passed on all 3 `.ph` files.
- **ASan + UBSan (`ASAN_OPTIONS=symbolize=0:detect_leaks=0`)**:
  - `phasefable_fd_check_asan`: **PASS** (full run, 0 ASan/UBSan errors; LSan disabled via `detect_leaks=0`).
  - `phasefable_infer_asan`: **PASS** (full run, 0 ASan/UBSan errors; LSan disabled via `detect_leaks=0`).
  - `phasefable_train_ablate_asan`: **PASS** (bounded 10s live training run covering full Arm A + start of Arm B, `0` errors).
- **TSan (`TSAN_OPTIONS=symbolize=0:halt_on_error=1`)**:
  - `phasefable_fd_check_tsan`: **PASS** (full run, `0` races).
  - `phasefable_infer_tsan`: **PASS** (full run, `0` races).
  - `phasefable_train_ablate_tsan`: **PASS** (bounded 10s live training run, `0` races).
- **Peak RSS (`/usr/bin/time -l`, v2)**: `20,643,840` bytes (**19.69 MiB** / **20.64 MB**), strictly `< 512 MB`.

---

## 5. PhaseFable-5.2 v4 (RoPE + 2-Stage Progressive Ternary + 2,000 Batches + Anderson DEQ)
Upgraded `demos/08_phasefable_5_2/phasefable_train_ablate.ph` with exact `sin/cos` RoPE (`max_rel_err = 3.38e-10`), 2-stage progressive `tanh(temp * w)` (`temp: 1 -> 8`) -> `1.58-bit` STE, uniform depth curriculum `T ~ {2, 4, 8, 12, 16}`, spectral clamping (`<= 0.88`), `alpha = 0.5 * sigmoid(gamma_t)`, 2-step Anderson mixing, and `2,000` mini-batches (`B=16`, `32,000` sample-steps in `270.7s`):

| Effort (`Raw Greedy pass@1`) | Unseen Test Acc (%) | Live CPU `tok/s` | Speedup vs v2 (`21.9 tok/s`) | Early Exits |
|---|---:|---:|---:|---:|
| **`T = 2`** (`low`) | `69.0%` | **`6,153.6 tok/s`** | **281x** | `0` |
| **`T = 4`** (`med`) | **`73.0%`** (**14.6x** vs Baseline-TF) | **`3,692.1 tok/s`** | **169x** | `0` |
| **`T = 8`** (`high`) | `71.0%` | **`1,945.5 tok/s`** | **88.8x** | `4` |
| **`T = 16`** (`max`) | `71.0%` | **`1,130.2 tok/s`** | **51.6x** | `2,020` |

- **Training Throughput**: `132.76 ms/batch` (`B=16`, `8.30 ms/sample`), `32,000` sample-steps in `270.69s`.
- **Packed `.phbin` v4**: **`24,196` bytes (`23.63 KB`)**, `crc32 = 442677445`.
- **Peak RSS (`/usr/bin/time -l`, v4)**: `53,854,208` bytes (**51.36 MiB** / **53.85 MB**), strictly `< 512 MB`, with `bitnet_live_allocs() == 0 && mpo_live_allocs() == 0`.
- **Silicon Kernel Parity & RoPE FD (`phasefable_fd_check.ph`)**: `bitnet_gemv_t2_cpu vs ref max_diff = 0.0`, `RoPE max_rel_err = 3.38e-10 < 1e-5`, verified under `--opt-level 3`, ASan+UBSan (`ASAN_OPTIONS=symbolize=0:detect_leaks=0`: `0` ASan/UBSan errors; LSan disabled via `detect_leaks=0`), and TSan (`0` races).

---

## 6. Tri-Teacher Distillation (`<NEON>` + `<OPUS>` + `<HYDROGEN>`) & Demo 10 Transfer
- **Additional FD Checks (`phasefable_fd_check.ph`)**:
  - `Tri-Teacher router_bal_max_rel_err`: **`2.046e-10`** (`< 1e-5`, PASS)
  - `Tri-Teacher kl_expert_max_rel_err` (`tau = 2.0`): **`2.446e-10`** (`< 1e-5`, PASS)
  - **ASan+UBSan & TSan**: **PASS** (`0` ASan/UBSan errors with LSan disabled via `detect_leaks=0`, `0` TSan races, `bitnet_live_allocs() == 0 && mpo_live_allocs() == 0`).
- **Tri-Teacher Variant (`D=128, B=16, 1,400 batches`) Observed Results**:
  - Training speed: `161.11 ms/batch` (`10.07 ms/sample`).
  - Effort scaling (Raw Greedy `pass@1`): `T=2` -> **`57%` (`2,557.9 tok/s`)**, `T=4` -> `56%` (`1,417.9 tok/s`), `T=8` -> **`57%` (`718.7 tok/s`, `1,026` early exits)**, `T=16` -> `55%` (`847.9 tok/s`, `2,275` early exits).
  - **Verifier Best-of-4 (`K=4, T=8`)**: **`71.0%`** unseen test accuracy at **`1,146.6 tok/s`** (`14.2x` over the `5.0%` Baseline-TF).
  - Tri-Teacher packed `.phbin`: `33,412 B` (`32.63 KB`), `crc32 = 116452086`, Peak RSS **`57.58 MiB` (`60,375,040` bytes)**, `bitnet_live_allocs() == 0 && mpo_live_allocs() == 0`.
  - Visual asset: `demos/08_phasefable_5_2/phasefable_5_2_weights.png` converted via `sips`.
- **Demo 10 (`demos/10_phasedrift_3d/`)**: Powered by Tri-Teacher `PhaseFable-5.2-3D-Coder`, achieving **`100%`** unseen 20-prompt 3D AST spec fidelity (`0%` random baseline) at **`2.717 ms/game` (`3,680.1 tok/s`)**, generating 3 runnable 3D Pacejka drifting games (`971.8 FPS` CPU render, `0.165 ms` 10K-step physics = **`1.94x`** anti-DCE C++ `0.319 ms`, **`34.7x`** Node.js, **`78.8x`** Python; see `demos/10_phasedrift_3d/DEMO10_REPORT.md` for full Metal PBR & cinema video receipts).

