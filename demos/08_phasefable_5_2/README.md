# Phase Demo 8 — `PhaseFable-5.2` (v2 -> v4): DEQ-Loop + Wake-Sleep Associative Memory + 1.58-bit Ternary MPO + GRPO RL + RoPE/Anderson DEQ

**100% Pure Native Phase (`.ph`)** — **ZERO `extern "C"`**, **ZERO Python/PyTorch runtime**.

## Architecture (v2 Breakthroughs)
1. **Contractive Fixed-Point Input Injection (`DEQ-Loop`)**: Anchor input injection `W_inj * x_0` at every recursive latent step (`T = 2..16`), damped contractive update `mix = (1 - sigmoid(gamma_t)) * h_t + sigmoid(gamma_t) * Block(...)`, fixed-point `RMSNorm(mix, g_fp)`, contraction penalty `lambda_fp * ||h_T - h_{T-1}||^2`, and multi-depth curriculum `T in {2, 4, 8, 16}`.
2. **Wake-Sleep Symbolic Abstraction Bank + Factorized External Associative Memory**: `16 x 64` compressed `1.58-bit` ternary key-value memory bank (`mem_k`, `mem_v`) queried inside every latent loop and consolidated during periodic sleep phases, keeping the packed `.phbin` at **`17,284` bytes (`16.88 KB`)** in v2 and **`24,196` bytes (`23.63 KB`)** in v4 (`D=128`, RoPE + 2-stage progressive ternary + Anderson DEQ, reaching `73.0%` unseen test accuracy at `3,692.1 tok/s`).
3. **Hybrid MPO Tensor-Network + `1.58-bit` Ternary STE QAT + Constant-RAM Recurrent + Local Attention**: 4-core MPO (`mpo4_materialize`) + `1.58-bit` ternary STE (`{-1, 0, +1} * row_scale`) + `O(D)` GRU-style recurrent state + sliding-window causal attention (`win = 12`) + 4-expert sparse MoE.
4. **Neuro-Symbolic Verifier-RL (`GRPO`, `G = 4`) + Closed-Loop Self-Correction**: Online policy-gradient RL against an exact symbolic verifier, plus test-time `<think> -> <verify> -> <ERR> -> <fix> -> <answer>` closed-loop self-correction across `effort_T = 2, 4, 8, 16`.

## Files
- `phasefable_fd_check.ph` — Central FD (`eps = 1e-6`) gradient verification across all v2 parameter groups (`max_rel_err = 5.24e-10 < 1e-5`) + native SME2 `mpo_verify_fd` (`3.00e-05`).
- `phasefable_train_ablate.ph` — Zero-leakage scaled benchmark (`Train=320 / Val=64 / Unseen Test=100`, `S=32`), matched-compute `Baseline-TF` vs `PhaseFable-5.2` v4 (`RoPE` + Anderson DEQ + `1.58-bit` ternary, `24,196 B` / `23.63 KB` `.phbin`, `73.0%` unseen test acc at `T=4`), `GRPO` RL, and weight-atlas export (`phasefable_5_2_weights.ppm` / `phasefable_5_2_weights.png`).
- `phasefable_infer.ph` — Standalone `.phbin` (`PHB5`) ternary loader (`crc32 = 3999903555`, `max_diff = 1.86e-09`) + unseen held-out `<think>...</think><answer>...</answer>` trace inspector.
- `phasefable_5_2_weights.png` — Visualized `64x64` packed `1.58-bit` ternary weight atlas.

## Build & Run
```bash
phasec check phasefable_fd_check.ph && phasec fmt --check phasefable_fd_check.ph
phasec build --opt-level 3 phasefable_fd_check.ph -o phasefable_fd_check && ./phasefable_fd_check

phasec build --opt-level 3 phasefable_train_ablate.ph -o phasefable_train_ablate && ./phasefable_train_ablate
phasec build --opt-level 3 phasefable_infer.ph -o phasefable_infer && ./phasefable_infer
```
