# Demo 9 (`09_phasefable_drafting_game`): AI-Programmed Drafting Game in Pure Native Phase

**100% Pure Native Phase (`.ph`)** — **ZERO `extern "C"`**, **ZERO Python/PyTorch runtime**.

## What It Demonstrates
1. **Neuro-Symbolic Drafting-Game Synthesizer (`phasefable_draft_coder.ph`)**: Trained from random initialization using `PhaseFable-5.2` (DEQ-Loop contractive latent reasoning + 4-Core MPO + `1.58-bit` Ternary STE + Constant-RAM Recurrent + Wake-Sleep AssocMem + GRPO Compiler/Balance RL), verified by Central Finite Differences (`max_rel_err = 5.13e-10 < 1e-5`).
2. **1-to-1 Pure-Phase AST-to-`.ph` Emitter**: Lowers synthesized 12-token canonical Program Graph / ASTs directly into compilable, `phasec fmt`-passing, zero-`extern "C"` Phase games:
   - `generated_phasedraft.ph` (Flagship)
   - `variant_synergy_boss.ph`
   - `variant_economy_counter.ph`
   - `variant_chrono_void.ph`
3. **10,000-Tournament Native Benchmark vs Python & Node.js**:
   - **Pure Native Phase (`generated_phasedraft`)**: `1.138 ms` (**`8,787,346 tournaments/sec`**)
   - **Node.js (`phasedraft_baseline.mjs`)**: `137.338 ms` (`72,812.8 tournaments/sec`) — Phase is **120.7x faster**
   - **Python 3 (`phasedraft_baseline.py`)**: `698.144 ms` (`14,323.7 tournaments/sec`) — Phase is **613.5x faster**
4. **Pure-Phase `1280x720` Visuals & 60 FPS Showcase Video (`phasedraft_render.ph`)**:
   - `renders/phasedraft_ai_coder_overview.png`
   - `renders/phasedraft_gameplay.png`
   - `phasefable_drafting_game_60fps.mp4` (`432` frames, `7.20s @ 60 FPS`; external render archive omitted from Git; verified keyframe in `renders/video_frame_5s.png`)

## See Also
- `DEMO9_REPORT.md` — Full empirical metrics, 4-arm ablation on 20 unseen specs, and sanitizer receipts.
- `PHASE_LANGUAGE_FEEDBACK.md` — Compiler, type-system, IR, and runtime feedback from building Demo 8 & Demo 9.
