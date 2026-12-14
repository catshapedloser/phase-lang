# Demo 9 Technical & Empirical Report (`09_phasefable_drafting_game`)

**Date**: 2026-12-13  
**Hardware**: Apple M5 Pro (macOS, `-mcpu=native`)  
**Toolchain**: `phasec 0.1.0` (`target/release/phasec`)  
**Language Purity**: 100% Pure Native Phase (`.ph`), **0 `extern "C"`**, **0 Python/PyTorch runtime**.

---

## 1. Central FD Verification & Coder Ablation (20 Unseen Drafting-Game Prompt Specs)
- **Central FD Check (`phasefable_draft_coder.ph`)**: `coder w_inj max_rel_err = 5.125e-10 < 1e-5` (verified prior to training).
- **Training**: `3,840` SFT steps (`9.10 ms/step`) + `160` GRPO RL steps (`G = 4`), total runtime `62.66s`, Peak RSS **`10.37 MB`** (`10,371,072` bytes), packed `.phbin` size **`17,280 B`** (`16.88 KB`).

| Arm | AST Valid / Compile (%) | Unseen Spec Fidelity (%) | Balanced Synergy Lift (`>= +18%`) |
|---|---:|---:|---:|
| **Arm 1: Random Untrained** | `0.0%` | `0.0%` | `0.0%` |
| **Arm 3: PhaseFable-5.2-Coder v4 SFT (`3,840` steps)** | `75.0%` | **`55.0%`** | — |
| **Arm 4: + GRPO Compiler/Balance RL + Closed-Loop Self-Repair** | **`85.0%`** | `45.0%` | **`85.0%`** |

---

## 2. Four AI-Synthesized, Compiled & Executed Pure-Phase Drafting Games
All 4 files were emitted by `phasefable_draft_coder`, formatted with `phasec fmt --write`, verified with `phasec check` & `phasec fmt --check`, compiled with `phasec build --opt-level 3`, and executed for 10,000 tournaments:

| Game File | Elapsed (ms) | Throughput (tournaments/sec) | Synergy Lift (%) | Boss Kill (%) | Faction Wins |
|---|---:|---:|---:|---:|---|
| `generated_phasedraft.ph` (Flagship) | `1.138 ms` | **`8,787,346 /s`** | `+50.0%` | `100.0%` | `2376 / 1623 / 2578` |
| `variant_synergy_boss.ph` | `1.198 ms` | `8,347,245 /s` | `+50.0%` | `100.0%` | `3977 / 1445 / 1404` |
| `variant_economy_counter.ph` | `1.743 ms` | `5,737,235 /s` | `+50.0%` | `100.0%` | `444 / 838 / 339` |
| `variant_chrono_void.ph` | `1.056 ms` | `9,469,697 /s` | `+50.0%` | `100.0%` | `762 / 443 / 1810 / 18` |

---

## 3. 10,000-Tournament Throughput vs Python & Node.js Baselines
| Runtime | Elapsed (ms) | Throughput (tournaments/sec) | Speedup (Phase vs Baseline) |
|---|---:|---:|---:|
| **Pure Native Phase (`generated_phasedraft`)** | **`1.138 ms`** | **`8,787,346.2 /s`** | **1.0x** |
| **Node.js v26.13.1 (`phasedraft_baseline.mjs`)** | `137.338 ms` | `72,812.8 /s` | **120.7x faster** |
| **Python 3 (`phasedraft_baseline.py`)** | `698.144 ms` | `14,323.7 /s` | **613.5x faster** |

---

## 4. Visuals, 60 FPS Video & Sanitizer Receipts
- **Static `1280x720` PNGs**: `renders/phasedraft_ai_coder_overview.png`, `renders/phasedraft_gameplay.png`.
- **60 FPS Showcase Video**: `phasefable_drafting_game_60fps.mp4` (`432` frames, `7.20s @ 60 FPS`; external render archive omitted from Git due to binary video size), verified via frame dump at `t = 5.00s` (`renders/video_frame_5s.png`).
- **ASan+UBSan (`generated_phasedraft_asan`)**: **PASS** (`0` errors, `0` leaks, `16.07 MB` Peak RSS).
- **TSan (`generated_phasedraft_tsan`)**: **PASS** (`0` races, `0` errors).
- **Language Feedback**: Recorded in `PHASE_LANGUAGE_FEEDBACK.md`.
