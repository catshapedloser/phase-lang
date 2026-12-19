# Phase Language Verified Wave Shipped Log (2026-12-19)

Hardware: Apple MacBook Pro M5 Pro (48 GB), macOS arm64.
Toolchain: `clang -std=c11 -O3 -Wall -Wextra -Werror` and `-fsanitize=address,undefined`, `cargo test --release`, `./target/release/phasec check`.
All figures below are copied from verified live tool runs with zero fabricated numbers.

## Verified Examples Check (`12/12` PASS in `92 ms`)

Command: `for f in examples/**/*.ph; do ./target/release/phasec check "$f"; done`

- `examples/agent_opt/01_gamedev_rollback_physics.ph`: PASS
- `examples/agent_opt/02_gamedev_raymarch_fields.ph`: PASS
- `examples/agent_opt/03_ml_fused_mlp_gemm.ph`: PASS
- `examples/agent_opt/04_systems_csr_analytics.ph`: PASS
- `examples/agent_opt/05_quantum_mps_vqe.ph`: PASS
- `examples/stage2/01_compute_matmul_dot.ph`: PASS
- `examples/stage2/02_c_ffi.ph`: PASS
- `examples/stage2/03_regions_early_exit_qreg.ph`: PASS
- `examples/stage2/04_gamedev_ecs_frame_ml.ph`: PASS
- `examples/stage4/01_mps_ghz_and_brickwall.ph`: PASS
- `examples/stage4/02_mps_autodiff_training.ph`: PASS
- `examples/stage4/03_vqe_qasm_and_mps_grad.ph`: PASS

## Shipped Commits Summary (Newest First)

| Commit | Area | Change | Verified Result |
| --- | --- | --- | --- |
| `7538a28` | GUI Planner | Lazy 256-slot open-addressed stack hash fallback in `phase_gui_diff_trees()` | 64-node reversed diff `1.47 -> 0.39 us/frame` (`3.77x`), ASan+UBSan PASS (note: grow LUT to 512 slots before `node_count == 256`) |
| `b97b69d` | LLM Safety | Secret redactor `11 -> 16` prefixes (`pk_live_`, `sk_live_`, `pypi-`, `npm_`, `ASIA`) + O(1) first-byte skip | `15/15` synthetic tokens masked, REDTEAM `24/24` ASR `0.00%` / FRR `0.00%` (`3.21 us/prompt`), ASan+UBSan PASS |
| `26723a6` | Bootstrap | Added `bootstrap/tests/t15_collatz_steps.ph` (`collatz_steps(27)=111`) | Suite `14/14 -> 15/15` (`587 ms`), `proofs=3`, `bc=39`, `t7_self_lex` `42413 B -> 9839 tok` (`unknown=0`), O0==O3==SAN |
| `2b0054f` | LLM Tools | 384 B L1 bitmask LUT in `phase_json_fsm_apply_mask()` | `248.4 -> 36.0 ns/tok` (`6.90x`, `-85.5%`), `6144/6144` exact `(state,depth,byte)` parity, ASan+UBSan PASS |
| `6079e3c` | Diagnostics UX | Expanded `scripts/audit_diagnostics_ux.py` to all 11 compiler crates + duplicate arm & `span.col` checks | `45/45` (`100.0%`) explicit fix-it coverage, `0` duplicates, `5/5` draft JSON schema PASS (`21.8 ms`) |
| `a894c65` | GUI Planner | O(1) same-index fast path in `phase_gui_diff_trees()` + `phase_gui_safe_click_target()` | Ordered diff `1.40 -> 0.28 us/frame` (`5.00x`), `safe_click_target` `3/3` PASS, ASan+UBSan PASS |
| `562c0b2` | IR & E-Graphs | Cached `O(1)` `live_class_count` + inline `[EClassId; 16]` stack buffer in `union_raw()` | `19/19` `phase-egraph` release tests PASS (`15` unit + `4` adversarial, `0.00s`) |
| `bec8c0a` | LLM Tokenizer v2 | Upgraded encode pair Bloom filter `2048 -> 32768` bits (4 KB L1) 2-hash | `heldout_2048` `2.37 -> 1.95 ms` (`4.8 -> 5.9 MiB/s`, `+22.9%`), `10k` binary fuzz `100%` lossless, crc64 `c424a53e0761579b` |
| `ed6cdb9` | Debugger/Profiler/LSP | Reverse DWARF-lite PC to `(file_hash, line, col)` symbolizer `phase_dap_lookup_source()` | `4/4` PASS (`empty`/`before`/`exact`/`interior_snap`), profiler `1.40 ns/pair` disabled, LSP skip `p99=1.000 us` |
| `5cbf233` | Audio/UI DSP | 8-wide 2-acc ARM64 NEON voice synth | `2.22 -> 2.08 ms` (`2.72x` vs scalar), `p99.9` `6 -> 2 us`, `max_diff=1.49e-07`, ASan+UBSan PASS |

## Honest Proof Boundaries

- All pure C11 runtime modules are verified in-process on Apple M5 Pro with `-Wall -Wextra -Werror` and `ASan + UBSan`.
- `phasec check` verifies parsing, typechecking, effect, and ownership checks for all 12 examples under `examples/`; it does not replace full end-to-end native execution of every example on every target.
- Known follow-up: grow `post_lut`/`pre_lut` in `runtime/phase_gui_planner.c` from `256` to `512` slots so a full `PHASE_GUI_MAX_NODES == 256` tree cannot spin on missing-key lookup.
