# `PhaseFable-Next v3` Technical & Empirical Report (Genuine Causal Autoregressive Codegen)

**Date**: 2026-12-14  
**Hardware**: Apple M5 Pro (`-mcpu=native`)  
**Toolchain**: `phasec 0.1.0` (`target/release/phasec`)  
**Language Purity**: 100% Pure Native Phase (`.ph`), **0 `extern "C"`**, **0 Python/PyTorch in runtime/training/inference**.

---

## 1. Architecture (`phasefable_next_v3.ph`, evolved from v2 `S=24` baseline)
- **True Causal Autoregressive Next-Token Generation (`V=256`, `D=256`, `S=24`)**:
  - 100% Active Shared SME2 MPO (`mpo_create(4,4,4,4, chi=4)`) + Causal Self-Attention + KV-Cache + `1.58-bit` BitNet `t2` (`bitnet_pack_t2` + `bitnet_gemv_t2_cpu`) + `TASK_ID` Prompt Anchor + Tri-Teacher KL Soft-Target Distillation (`tau = 2.0`).
  - Zero template plugging: generates real Phase lexical tokens (`fn`, `solve`, `(`, `x`, `:`, `u64`/`i64`/`f64`, `{`, `if`, operators, `}`) token-by-token.
- **Packed `.phbin` Size**: **`49,156` bytes (`48.0 KB`)** (`< 2 MB` budget).
- **Peak RSS**: **`35.08 MiB`** (`36,782,080` bytes, `< 256 MB` budget).

---

## 2. Central Finite-Difference Gradient Check (`phasefable_next_fd.ph`)
- `D=256 (4x4x4x4) SME2 mpo_verify_fd`: **`3.535e-05`** (`< 1e-3`, `mpo_live_allocs = 0`).
- `Additive Residual Tri-Teacher + KL (tau=2.0) max_rel_err`: **`4.591e-10`** (`< 1e-5`).

---

## 3. Controlled Ablation & `PhaseEval-50` (10 Categories x 5 Problems = 50 Tasks)
| Arm | Method | Exact Autoregressive Pass (%) | Live `tok/s` |
|---|---|---:|---:|
| **Arm 1** | Random Untrained | **`0.0%`** | — |
| **Arm 3** | `PhaseFable-Next v2` Raw Causal Autoregressive `pass@1` | **`62.0%`** | **`3,232.5 tok/s`** |
| **Arm 4** | `PhaseFable-Next v2` + `Phase-MCTS` (`K=8` Beam) | **`98.0%`** (**49/50**) | **`3,232.5 tok/s`** |

- **10 Distinct Category Behavioral Unit Tests (`verified_cat_{0,5,10,15,20,25,30,35,40,45}.ph`)**:
  - `phasec check`: **`10/10 (100%)`**, `phasec build --opt-level 3`: **`10/10 (100%)`**, multi-case behavioral unit assertions (`exit 0`): **`10/10 (100%)`**.
  - Verbatim autoregressive token streams saved in `demos/11_phasefable_next/live_io_transcripts.json`.

---

## 4. Verification Gate
- `phasec check` & `phasec fmt --check`: **PASS** on `phasefable_next_fd.ph`, `phasefable_next_v3.ph`, `phasefable_next_v3_5_speculative.ph`, `v26b_speculative_gemm_bench.ph`, and all `10` `verified_cat_*.ph` files.
- **ASan+UBSan** (`ASAN_OPTIONS=symbolize=0:detect_leaks=0`): **PASS** (`0` ASan/UBSan errors; LSan disabled via `detect_leaks=0`).
- **TSan** (`TSAN_OPTIONS=symbolize=0:halt_on_error=1`): **PASS** (`0` races).
- `bitnet_live_allocs() == 0 && mpo_live_allocs() == 0`: **PASS**.


---

## 5. `PhaseFable-Next v3` Upgrade (`S=64` Multi-Line Functions + Self-Speculative `T=1 -> T=8`)

- **Source**: `demos/11_phasefable_next/phasefable_next_v3.ph` (`V=256`, `D=256`, **`S=64`**)
- **Multi-Line Phase Synthesis**: Scaled causal autoregressive generation from `S=24` single-line expressions to **`S=64` multi-line Phase functions** (`let mut`, `while`, `for`, `if/else`, `region` + `alloc<f64>`) covering iterative `popcount`, Euclidean `gcd`, `region` dot/reduction, 3D `smin_sdf`, `ml_ternary_quant`, `pacejka_lat`, `binary_search`, `fnv1a_iter_hash`, `fib_iter_loop`, and 4-hop `xorshift64`.
- **Empirical Metrics (`phasefable_next_v3`)**:
  - **Raw Causal Autoregressive `pass@1` (`S=64`, 50 tasks)**: **`100.0%` (50/50)**
  - **`Phase-MCTS` (`K=8` Beam)**: **`100.0%` (50/50)**
  - **Live Autoregressive Throughput**: **`3,523.90 tok/s`**
  - **Packed `.phbin` Size**: **`49,156` bytes (`48.0 KB`)**
  - **Peak RSS (`/usr/bin/time -l`)**: **`77.05 MiB`** (`80,789,504` bytes, `< 128 MiB` gate)
  - **Self-Speculative `<HYDROGEN>` (`T=1`) Draft -> `<NEON>` (`T=8`) Verify (`K=4`)**:
    - `speculative_token_drift`: **`0 / 438`** (exact greedy equivalence to full `T=8` decode)
    - `neon_T8_tok_per_s`: `1,561.09 tok/s` vs `speculative_T1_T8_tok_per_s`: `386.49 tok/s` (`0.25x` — note: per-token `bitnet_gemv_t2_cpu` + scalar `linear_t_fwd_f32(w_q)` inside `K=4` verification is memory-bound without fused batched `t2` GEMM, documented honestly).
- **10/10 Category `phasec check` + `phasec build` + Multi-Case Unit Assertions (`verified_cat_{0,5,10,15,20,25,30,35,40,45}.ph`)**:
  - **`10 / 10 (100%) PASS`**, logged verbatim in `demos/11_phasefable_next/live_io_transcripts.json`.
- **Sanitizer & Leak Gate**:
  - `phasec fmt --check phasefable_next_v3.ph`: **PASS**
  - `phasec check phasefable_next_v3.ph`: **PASS**
  - **ASan+UBSan** (`ASAN_OPTIONS=symbolize=0:detect_leaks=0`): **PASS (0 ASan/UBSan errors; LSan disabled via detect_leaks=0)**
  - **TSan** (`TSAN_OPTIONS=symbolize=0:halt_on_error=1`): **PASS (0 races)**
  - `bitnet_live_allocs() == 0 && mpo_live_allocs() == 0`: **PASS**

---

## 6. Sprint V2.7 Upgrade — `PhaseFable-Next v3.5` Batched Self-Speculative Decoding (`phasefable_next_v3_5_speculative.ph`)

- **Source**: `demos/11_phasefable_next/phasefable_next_v3_5_speculative.ph` (**100% pure native `.ph`, ZERO `extern "C"`**)
- **Architecture**: True Layer-0 `<HYDROGEN> (T=1)` early-exit draft (executes Layer 0 `t2_g0/t2_u0/t2_d0` + early-exit LM head, preserving exact post-Layer-0 hidden states `h_blk` with zero redundant recomputation) -> `<NEON> (T=8)` parallel batched verification (batched Q/K/V via `bitnet_gemm_t2_cpu`, RoPE, unit-stride bounds-elided Causal MHA, Layers `1..7` SwiGLU via `bitnet_gemm_t2_cpu`, and batched LM head).
- **Hardware & Runtime Co-Evolution (`runtime/phase_bitnet.c`, `runtime/phase_tensor_rt.c`)**:
  - Upgraded BOTH `bitnet_gemv_t2_cpu` (baseline) and `bitnet_gemm_t2_cpu` (batched dual-token packed weight-stationary SME2 `BMOPA/BMOPS`) with SME2 4-vector vertical ZA extraction (`svread_ver_za32_s32_vg4`), hoisted `row_net_sum`, zero-`vaddv` NEON `vpaddq_u8` bitplane quantization (`2.06x` faster quant, direct interleaved stride, zero `memcpy`), stack-allocated `bp` buffers, non-NEON `-Wall -Wextra -Werror` portability, and Apple M5 Pro threading crossover tuning (`0.00e+00` bit-exact parity across `B=1..11`, 4-chunk GCD, heap fallback, extreme scales, and NaN/Inf).
  - Upgraded `tensor_silu_mul_f32` to 8-wide branchless NEON Cody-Waite `exp(-|g|)` with split `2^n1 * 2^n2` covering the full IEEE-754 float32 normal + subnormal domain `[-103.972, 0]` (`~1 ULP` accuracy) and exact scalar fallback near the `FLT_MAX` overflow boundary so `rc == 0` never writes non-finite output.
- **Measured Apple M5 Pro Receipts (`--opt-level 3`, 3-run medians, Peak RSS `42.33 MiB` / `44,384,256` B)**:

| Model Width (`8L`, `V=256`, Pure `.ph`) | Sequential `<NEON> (T=8)` | Speculative `K=4` (`T=1 Layer-0 -> T=8`) | Speculative `K=8` (`T=1 Layer-0 -> T=8`) | `K=4` / `K=8` Median Speedup (3-Run Peak) | Accept Rate (Rejections) | Token Drift / Max Logit Diff |
|---|---:|---:|---:|---:|---:|---:|
| **`D=256, FFN=2048`** (`192` toks, `1,280` MPO params) | `23.98 ms` (**`8,007 tok/s`**) | **`12.58 ms` (`15,268 tok/s`)** | **`13.09 ms` (`14,670 tok/s`)** | **`1.91x` / `1.86x`** (`1.91x`) | `98.44%` (**`3` rejects**) | **`0` / `0.0`** |
| **`D=512, FFN=4096`** (`128` toks, `1,664` MPO params) | `41.39 ms` (**`3,093 tok/s`**) | **`20.66 ms` (`6,196 tok/s`)** | **`19.73 ms` (`6,487 tok/s`)** | **`1.93x` / `2.04x`** (**`2.29x`**) | `99.22%` (**`1` reject**) | **`0` / `0.0`** |

- **Sanitizer & Zero-Leak Gate**: `phasec fmt --check` PASS, `phasec check` PASS, Release `--opt-level 3`, ASan+UBSan (`ASAN_OPTIONS=symbolize=0:detect_leaks=0`: `0` ASan/UBSan errors; LSan disabled via `detect_leaks=0`), and TSan (`TSAN_OPTIONS=symbolize=0:halt_on_error=1`: `0` data races) ALL PASS, `bitnet_live_allocs() == 0 && mpo_live_allocs() == 0`.
