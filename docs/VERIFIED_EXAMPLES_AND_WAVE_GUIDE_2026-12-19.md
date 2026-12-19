# Phase Language Verified Examples & Quickstart Guide (2026-12-19)

This guide records the live `target/release/phasec check` audit of every `.ph` file under `examples/` on Apple M5 Pro, plus one-line commands to run the latest runtime and tooling modules shipped on `main`.

## 1. Live Example Audit (`phasec check`, 148 ms total)

- Passing examples: `22/22` (`examples/stage2`, `examples/stage4`, `examples/side_by_side`, `examples/agent_opt`, `examples/agent_opt/autotuned`)
- Intentional negative diagnostic drafts: `5/5` failed with expected error codes (`examples/agent_opt/drafts`)
- Total `.ph` files checked: `27`

### Passing Examples (22/22)

| Group | File | Status |
| --- | --- | --- |
| `stage2` | `examples/stage2/01_compute_matmul_dot.ph` | PASS |
| `stage2` | `examples/stage2/02_c_ffi.ph` | PASS |
| `stage2` | `examples/stage2/03_regions_early_exit_qreg.ph` | PASS |
| `stage2` | `examples/stage2/04_gamedev_ecs_frame_ml.ph` | PASS |
| `stage4` | `examples/stage4/01_mps_ghz_and_brickwall.ph` | PASS |
| `stage4` | `examples/stage4/02_mps_autodiff_training.ph` | PASS |
| `stage4` | `examples/stage4/03_vqe_qasm_and_mps_grad.ph` | PASS |
| `side_by_side` | `examples/side_by_side/01_parallel_reduce/phase.ph` | PASS |
| `side_by_side` | `examples/side_by_side/02_matmul_tile/phase.ph` | PASS |
| `side_by_side` | `examples/side_by_side/03_graph_pagerank/phase.ph` | PASS |
| `side_by_side` | `examples/side_by_side/04_mps_autodiff/phase.ph` | PASS |
| `side_by_side` | `examples/side_by_side/05_vqe_hybrid/phase.ph` | PASS |
| `agent_opt` | `examples/agent_opt/01_gamedev_rollback_physics.ph` | PASS |
| `agent_opt` | `examples/agent_opt/02_gamedev_raymarch_fields.ph` | PASS |
| `agent_opt` | `examples/agent_opt/03_ml_fused_mlp_gemm.ph` | PASS |
| `agent_opt` | `examples/agent_opt/04_systems_csr_analytics.ph` | PASS |
| `agent_opt` | `examples/agent_opt/05_quantum_mps_vqe.ph` | PASS |
| `agent_opt/autotuned` | `examples/agent_opt/autotuned/01_gamedev_rollback_physics_best.ph` | PASS |
| `agent_opt/autotuned` | `examples/agent_opt/autotuned/02_gamedev_raymarch_fields_best.ph` | PASS |
| `agent_opt/autotuned` | `examples/agent_opt/autotuned/03_ml_fused_mlp_gemm_best.ph` | PASS |
| `agent_opt/autotuned` | `examples/agent_opt/autotuned/04_systems_csr_analytics_best.ph` | PASS |
| `agent_opt/autotuned` | `examples/agent_opt/autotuned/05_quantum_mps_vqe_best.ph` | PASS |

### Intentional Diagnostic Drafts (5/5 rejected as designed)

| Draft File | Expected Diagnostic | Location |
| --- | --- | --- |
| `examples/agent_opt/drafts/01_gamedev_rollback_physics_draft.ph` | `E_NO_ACTIVE_REGION` | `66:16` |
| `examples/agent_opt/drafts/02_gamedev_raymarch_fields_draft.ph` | `E_PAR_ALIAS` | `5:5` |
| `examples/agent_opt/drafts/03_ml_fused_mlp_gemm_draft.ph` | `E_BORROW_ALIAS` | `39:16` |
| `examples/agent_opt/drafts/04_systems_csr_analytics_draft.ph` | `E_REGION_ESCAPE` | `66:3` |
| `examples/agent_opt/drafts/05_quantum_mps_vqe_draft.ph` | `E_QUANTUM_SHARED_BORROW` | `4:7` |

## 2. Quickstart Commands for Recent 2026-12-19 Modules

Run any of these from the repository root:

```sh
# Package registry & tamper-evident lockfile self-test (commit de0fe32)
python3 scripts/phase_pkg_registry.py

# Repo symbol indexer, strict patch verifier & live phasec self-repair (commit 3e99a09)
python3 scripts/phase_coding_agent_loop.py

# Corpus SHA-256 dedup, proof-shard audit & Chinchilla table (commit d8ba7e1)
python3 scripts/build_corpus_manifest.py

# E-graph soundness, adversarial tests & 5-run perf bench (commit a831223)
cargo test -p phase-egraph --release
cargo test -p phase-egraph --release --test egraph_perf_bench -- --nocapture

# Zero-heap embedded RTOS scheduler, checked MMIO & ISR ring (commit d860661)
clang -std=c11 -O3 -Wall -Wextra -Werror runtime/phase_embedded_rtos.c runtime/test_phase_embedded_rtos.c -o /tmp/t_rtos && /tmp/t_rtos

# LLM chat template, response-only SFT loss mask & DPO/SimPO losses (commit d41259b)
clang -std=c11 -O3 -Wall -Wextra -Werror runtime/phase_llm_align.c runtime/test_phase_llm_align.c -o /tmp/t_align -lm && /tmp/t_align

# LLM tokenizer v2 with adjacent-pair Bloom filter (commit 2c358f3)
clang -std=c11 -O3 -Wall -Wextra -Werror runtime/phase_llm_tok_v2.c runtime/test_phase_llm_tok_v2.c -o /tmp/t_tok2 && /tmp/t_tok2

# Fused BitNet b1.58 absmean_quant_i8 in ARM64 NEON + Metal AIR compile (commit 16d1814)
clang -std=c11 -O3 -Wall -Wextra -Werror runtime/phase_gpu_kernel_simd.c runtime/test_phase_gpu_kernel_simd.c -o /tmp/t_gks -lm && /tmp/t_gks
xcrun -sdk macosx metal -c runtime/phase_gpu_kernels.metal -o /tmp/pgk.air
```

## 3. Honest Proof Boundaries

- All `22` passing examples and `5` intentional negative drafts were verified with `target/release/phasec check` (static/type/effect/borrow/region checking). Not all examples were executed end-to-end as compiled native binaries during this sweep.
- The standalone runtime and tooling modules are verified via their own unit tests, sanitizers, or self-tests as listed above; see each commit message and the Phase Language R&D Hub for exact hardware metrics and scope boundaries.
